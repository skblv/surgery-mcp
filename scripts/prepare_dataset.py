"""Build a Surgical Video MCP corpus archive (.npz + .json) and media assets from 1 Hz CSV labels.

Expected CSV format (one file per procedure, named ``<VIDEO_ID>.csv``):
    second,phase,instrument[,verb][,target]

Multiple rows may share the same ``second`` when several actions are active at once.
Leave action columns blank on seconds where no instrument/action is in view.
"""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

COMPONENT_ORDER = ("instrument", "verb", "target")
THUMBNAIL_STRIDE_SECONDS = 5
THUMBNAIL_WIDTH = 240
THUMBNAIL_HEIGHT = 135


def natural_key(name: str) -> list[int | str]:
    """Sort video IDs naturally so VID2 comes before VID10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def normalise_label(value: object) -> str:
    """Normalise a label cell to lower_snake_case, or empty string when blank."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    cleaned = str(value).strip()
    if not cleaned:
        return ""
    return re.sub(r"[\s-]+", "_", cleaned).lower()


def build_corpus_archive(
    labels_dir: Path,
    output_npz: Path,
    metadata: dict[str, object],
) -> list[str]:
    """Pack all ``*.csv`` label files in ``labels_dir`` into one ``.npz`` corpus archive."""
    csv_files = sorted(labels_dir.glob("*.csv"), key=lambda p: natural_key(p.stem))
    if not csv_files:
        raise FileNotFoundError(f"No CSV label files found in {labels_dir}")

    first_cols = set(pd.read_csv(csv_files[0], nrows=0).columns)
    if "second" not in first_cols or "phase" not in first_cols:
        raise ValueError("Each CSV must contain at least 'second' and 'phase' columns.")
    components = tuple(col for col in COMPONENT_ORDER if col in first_cols)
    if not components:
        raise ValueError(f"Each CSV must contain at least one action column from {COMPONENT_ORDER}.")

    phase_names: list[str] = []
    phase_index: dict[str, int] = {}
    component_names: dict[str, list[str]] = {c: [] for c in components}
    component_index: dict[str, dict[str, int]] = {c: {} for c in components}
    action_tuples: list[tuple[int, ...]] = []
    action_index: dict[tuple[int, ...], int] = {}

    per_video_phases: list[np.ndarray] = []
    per_video_actions: list[list[tuple[int, int]]] = []
    video_ids: list[str] = []

    for csv_path in csv_files:
        video_id = csv_path.stem
        frame_df = pd.read_csv(csv_path, dtype=str)
        if frame_df.empty:
            raise ValueError(f"{csv_path} is empty")
        frame_df["second"] = frame_df["second"].astype(int)
        duration = int(frame_df["second"].max()) + 1
        phases = np.full(duration, -1, dtype=np.int64)
        active_pairs: list[tuple[int, int]] = []

        for row in frame_df.itertuples(index=False):
            sec = int(row.second)
            if sec < 0:
                raise ValueError(f"{csv_path}: negative second {sec}")
            phase_label = normalise_label(row.phase)
            if not phase_label:
                raise ValueError(f"{csv_path}: missing phase at second {sec}")
            if phase_label not in phase_index:
                phase_index[phase_label] = len(phase_names)
                phase_names.append(phase_label)
            phases[sec] = phase_index[phase_label]

            raw_values = [normalise_label(getattr(row, comp, "")) for comp in components]
            if any(raw_values):
                comp_ids: list[int] = []
                for comp, val in zip(components, raw_values, strict=True):
                    label = val or f"null_{comp}"
                    if label not in component_index[comp]:
                        component_index[comp][label] = len(component_names[comp])
                        component_names[comp].append(label)
                    comp_ids.append(component_index[comp][label])
                key = tuple(comp_ids)
                if key not in action_index:
                    action_index[key] = len(action_tuples)
                    action_tuples.append(key)
                active_pairs.append((sec, action_index[key]))

        # Fill any unannotated intermediate second with the preceding phase (or first phase).
        last_phase = int(phases[phases >= 0][0])
        for sec in range(duration):
            if phases[sec] < 0:
                phases[sec] = last_phase
            else:
                last_phase = int(phases[sec])

        video_ids.append(video_id)
        per_video_phases.append(phases)
        per_video_actions.append(active_pairs)

    offsets = np.zeros(len(video_ids) + 1, dtype=np.int64)
    for i, phases in enumerate(per_video_phases):
        offsets[i + 1] = offsets[i] + len(phases)

    total_seconds = int(offsets[-1])
    num_actions = len(action_tuples)
    phase_by_second = np.concatenate(per_video_phases).astype(np.int64)
    action_count_by_second = np.zeros((total_seconds, num_actions), dtype=np.uint8)
    for i, pairs in enumerate(per_video_actions):
        base = int(offsets[i])
        for sec, aid in pairs:
            if action_count_by_second[base + sec, aid] < 255:
                action_count_by_second[base + sec, aid] += 1

    action_components = (
        np.array(action_tuples, dtype=np.int64) if action_tuples else np.zeros((0, len(components)), dtype=np.int64)
    )

    arrays: dict[str, np.ndarray] = {
        "components": np.array(components),
        "phase_names": np.array(phase_names),
        "action_components": action_components,
        "video_ids": np.array(video_ids),
        "video_offsets": offsets,
        "phase_by_second": phase_by_second,
        "action_count_by_second": action_count_by_second,
    }
    for comp in components:
        arrays[f"{comp}_names"] = np.array(component_names[comp])

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **arrays)
    output_npz.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return video_ids


def prepare_media(videos_dir: Path, media_dir: Path, video_ids: list[str], copy_videos: bool) -> None:
    """Link/copy MP4 videos into ``media/full/<ID>/video.mp4`` and generate 5 s timeline thumbnails."""
    ffmpeg = shutil.which("ffmpeg")
    for video_id in video_ids:
        source = videos_dir / f"{video_id}.mp4"
        if not source.is_file():
            continue
        full_dir = media_dir / "full" / video_id
        full_dir.mkdir(parents=True, exist_ok=True)
        dest_video = full_dir / "video.mp4"
        if dest_video.exists() or dest_video.is_symlink():
            dest_video.unlink()
        if copy_videos:
            shutil.copy2(source, dest_video)
        else:
            dest_video.symlink_to(source.resolve())

        if ffmpeg:
            thumbs_dir = media_dir / "thumbs" / video_id
            thumbs_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(source),
                    "-vf",
                    f"fps=1/{THUMBNAIL_STRIDE_SECONDS},scale={THUMBNAIL_WIDTH}:{THUMBNAIL_HEIGHT}",
                    "-q:v",
                    "5",
                    "-start_number",
                    "0",
                    str(thumbs_dir / "%05d.jpg"),
                ],
                check=True,
            )


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Prepare a surgical video dataset for surgery-mcp.")
    parser.add_argument("--name", required=True, help="Lowercase dataset id (e.g. my_dataset).")
    parser.add_argument("--title", default=None, help="Human-readable dataset title.")
    parser.add_argument("--labels-dir", type=Path, required=True, help="Folder of <VIDEO_ID>.csv 1 Hz label files.")
    parser.add_argument("--videos-dir", type=Path, default=None, help="Optional folder of <VIDEO_ID>.mp4 videos.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Output data directory (default: ./data).")
    parser.add_argument("--phase-word", default="phase", help="Workflow unit name: 'phase' or 'step'.")
    parser.add_argument("--outside-phase", default=None, help="Optional phase label for out-of-patient time.")
    parser.add_argument("--description", default="", help="Optional short dataset description for agents.")
    parser.add_argument("--copy-videos", action="store_true", help="Copy MP4 files instead of symlinking.")
    args = parser.parse_args()

    metadata: dict[str, object] = {
        "name": args.name,
        "title": args.title or args.name.replace("_", " ").replace("-", " ").title(),
        "phase_word": args.phase_word,
        "outside_phase": args.outside_phase,
        "description": args.description,
    }
    output_npz = args.data_dir / "corpora" / f"{args.name}.npz"
    video_ids = build_corpus_archive(args.labels_dir, output_npz, metadata)
    print(f"Wrote {output_npz} ({len(video_ids)} procedures)")
    if args.videos_dir is not None:
        prepare_media(args.videos_dir, args.data_dir / "media", video_ids, copy_videos=args.copy_videos)
        print(f"Prepared media assets in {args.data_dir / 'media'}")


if __name__ == "__main__":
    main()
