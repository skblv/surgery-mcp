"""Build a Surgical Video MCP corpus archive (.npz + .json) and media assets from CSV labels.

One CSV per procedure, named ``<VIDEO_ID>.csv``. Supported time formats:
    - Timestamp column ``time``, ``timestamp``, or ``second`` (int/float seconds or ``mm:ss`` / ``hh:mm:ss``)
    - Interval columns ``start`` and ``end`` (seconds or ``mm:ss`` / ``hh:mm:ss``)
    - Frame index column ``frame`` together with ``--fps``

Label columns: optional ``phase`` plus any non-empty subset of ``instrument``, ``verb``, and ``target``.
Multiple rows may share a timestamp when several actions occur at once; leave action columns blank when
no instrument or action is in view.
"""

import argparse
import json
import math
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

COMPONENT_ORDER = ("instrument", "verb", "target")
TIME_COLUMN_CANDIDATES = ("time", "timestamp", "second")
DEFAULT_PHASE_LABEL = "procedure"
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


def parse_timestamp_seconds(raw: object, context: str) -> float:
    """Parse a timestamp given as seconds (int/float) or ``mm:ss`` / ``hh:mm:ss``."""
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{context}: empty timestamp")
    if ":" in text:
        parts = text.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"{context}: invalid timestamp {text!r}")
        numbers = [float(part) for part in parts]
        if any(math.isnan(num) or num < 0 for num in numbers):
            raise ValueError(f"{context}: invalid timestamp {text!r}")
        if len(parts) == 2:
            return numbers[0] * 60.0 + numbers[1]
        return numbers[0] * 3600.0 + numbers[1] * 60.0 + numbers[2]
    value = float(text)
    if math.isnan(value) or value < 0:
        raise ValueError(f"{context}: negative or NaN timestamp {text!r}")
    return value


def resolve_time_mode(columns: set[str], fps: float | None) -> tuple[str, str]:
    """Determine how rows encode time from the CSV header."""
    if "start" in columns and "end" in columns:
        return ("interval", "start")
    for candidate in TIME_COLUMN_CANDIDATES:
        if candidate in columns:
            return ("timestamp", candidate)
    if "frame" in columns:
        if fps is None or fps <= 0:
            raise ValueError("CSVs with a 'frame' column require a positive --fps value.")
        return ("frame", "frame")
    raise ValueError("Each CSV must have 'time'/'timestamp'/'second', 'start' and 'end', or 'frame' (with --fps).")


def register_label(name: str, names: list[str], index: dict[str, int]) -> int:
    """Insert a vocabulary label if unseen and return its integer id."""
    if name not in index:
        index[name] = len(names)
        names.append(name)
    return index[name]


def build_corpus_archive(
    labels_dir: Path,
    output_npz: Path,
    metadata: dict[str, object],
    fps: float | None = None,
) -> list[str]:
    """Pack all ``*.csv`` label files in ``labels_dir`` into one ``.npz`` corpus archive."""
    csv_files = sorted(labels_dir.glob("*.csv"), key=lambda path: natural_key(path.stem))
    if not csv_files:
        raise FileNotFoundError(f"No CSV label files found in {labels_dir}")

    first_cols = set(pd.read_csv(csv_files[0], nrows=0).columns)
    time_mode, time_col = resolve_time_mode(first_cols, fps)
    has_phase_col = "phase" in first_cols
    components = tuple(col for col in COMPONENT_ORDER if col in first_cols)
    if not components:
        raise ValueError(f"Each CSV must contain at least one action column from {COMPONENT_ORDER}.")

    phase_names: list[str] = []
    phase_index: dict[str, int] = {}
    component_names: dict[str, list[str]] = {comp: [] for comp in components}
    component_index: dict[str, dict[str, int]] = {comp: {} for comp in components}
    action_tuples: list[tuple[int, ...]] = []
    action_index: dict[tuple[int, ...], int] = {}

    per_video_phases: list[np.ndarray] = []
    per_video_action_counts: list[dict[tuple[int, int], int]] = []
    video_ids: list[str] = []

    for csv_path in csv_files:
        video_id = csv_path.stem
        label_row_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        if label_row_df.empty:
            raise ValueError(f"{csv_path} is empty")

        phase_votes_by_sec: dict[int, Counter[int]] = defaultdict(Counter)
        action_counts_at_stamp: dict[tuple[int, float], Counter[int]] = defaultdict(Counter)
        interval_action_counts: dict[int, Counter[int]] = defaultdict(Counter)
        max_second = -1

        for row in label_row_df.itertuples(index=False):
            raw_phase = normalise_label(getattr(row, "phase", "")) if has_phase_col else DEFAULT_PHASE_LABEL
            phase_id = register_label(raw_phase, phase_names, phase_index) if raw_phase else -1

            raw_values = [normalise_label(getattr(row, comp, "")) for comp in components]
            action_id = -1
            if any(raw_values):
                comp_ids = [
                    register_label(val or f"null_{comp}", component_names[comp], component_index[comp])
                    for comp, val in zip(components, raw_values, strict=True)
                ]
                key = tuple(comp_ids)
                if key not in action_index:
                    action_index[key] = len(action_tuples)
                    action_tuples.append(key)
                action_id = action_index[key]

            if time_mode == "interval":
                start_t = parse_timestamp_seconds(row.start, str(csv_path))
                end_t = parse_timestamp_seconds(row.end, str(csv_path))
                if end_t <= start_t:
                    raise ValueError(f"{csv_path}: interval end ({end_t}) must exceed start ({start_t})")
                start_sec = int(math.floor(start_t))
                end_sec = max(start_sec + 1, int(math.ceil(end_t)))
                max_second = max(max_second, end_sec - 1)
                for sec in range(start_sec, end_sec):
                    if phase_id >= 0:
                        phase_votes_by_sec[sec][phase_id] += 1
                    if action_id >= 0:
                        interval_action_counts[sec][action_id] += 1
            else:
                if time_mode == "frame":
                    assert fps is not None
                    frame_num = float(str(getattr(row, time_col)).strip())
                    if math.isnan(frame_num) or frame_num < 0:
                        raise ValueError(f"{csv_path}: invalid frame {frame_num}")
                    timestamp = frame_num / fps
                else:
                    timestamp = parse_timestamp_seconds(getattr(row, time_col), str(csv_path))
                sec = int(math.floor(timestamp))
                max_second = max(max_second, sec)
                if phase_id >= 0:
                    phase_votes_by_sec[sec][phase_id] += 1
                if action_id >= 0:
                    action_counts_at_stamp[(sec, timestamp)][action_id] += 1

        duration = max_second + 1
        phases = np.full(duration, -1, dtype=np.int64)
        for sec, votes in phase_votes_by_sec.items():
            phases[sec] = votes.most_common(1)[0][0]

        labelled = phases[phases >= 0]
        if len(labelled) == 0:
            default_id = register_label(DEFAULT_PHASE_LABEL, phase_names, phase_index)
            phases[:] = default_id
        else:
            last_phase = int(labelled[0])
            for sec in range(duration):
                if phases[sec] < 0:
                    phases[sec] = last_phase
                else:
                    last_phase = int(phases[sec])

        per_sec_counts: dict[tuple[int, int], int] = {}
        if time_mode == "interval":
            for sec, counts in interval_action_counts.items():
                for aid, count in counts.items():
                    per_sec_counts[(sec, aid)] = min(255, count)
        else:
            # Take the max simultaneous instance count across timestamps falling in the same second,
            # so higher-FPS predictions do not multiply counts by the frame rate.
            for (sec, _stamp), counts in action_counts_at_stamp.items():
                for aid, count in counts.items():
                    prev = per_sec_counts.get((sec, aid), 0)
                    per_sec_counts[(sec, aid)] = min(255, max(prev, count))

        video_ids.append(video_id)
        per_video_phases.append(phases)
        per_video_action_counts.append(per_sec_counts)

    offsets = np.zeros(len(video_ids) + 1, dtype=np.int64)
    for idx, phases in enumerate(per_video_phases):
        offsets[idx + 1] = offsets[idx] + len(phases)

    total_seconds = int(offsets[-1])
    num_actions = len(action_tuples)
    phase_by_second = np.concatenate(per_video_phases).astype(np.int64)
    action_count_by_second = np.zeros((total_seconds, num_actions), dtype=np.uint8)
    for idx, counts_map in enumerate(per_video_action_counts):
        base = int(offsets[idx])
        for (sec, aid), count in counts_map.items():
            action_count_by_second[base + sec, aid] = count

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
    """Link or copy MP4 videos into ``media/full/<ID>/video.mp4`` and generate timeline thumbnails."""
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
    parser.add_argument("--labels-dir", type=Path, required=True, help="Folder of <VIDEO_ID>.csv label files.")
    parser.add_argument("--videos-dir", type=Path, default=None, help="Optional folder of <VIDEO_ID>.mp4 videos.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Output data directory (default: ./data).")
    parser.add_argument("--fps", type=float, default=None, help="Frame rate when CSVs use a 'frame' column.")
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
    video_ids = build_corpus_archive(args.labels_dir, output_npz, metadata, fps=args.fps)
    print(f"Wrote {output_npz} ({len(video_ids)} procedures)")
    if args.videos_dir is not None:
        prepare_media(args.videos_dir, args.data_dir / "media", video_ids, copy_videos=args.copy_videos)
        print(f"Prepared media assets in {args.data_dir / 'media'}")


if __name__ == "__main__":
    main()
