"""Dataset metadata and discovery for packaged surgical video corpora."""

import json
from dataclasses import dataclass
from pathlib import Path


class UnknownDatasetError(ValueError):
    """Raised when a requested dataset id is not loaded."""


@dataclass(frozen=True)
class Dataset:
    """Metadata describing one annotated surgical video dataset."""

    name: str
    title: str
    phase_word: str = "phase"
    action_meaning: str = "one annotated action in view"
    outside_phase: str | None = None
    phases_in_sequence: bool = True
    description: str = ""
    license: str = ""
    citation: str = ""
    source_url: str = ""


def load_dataset_metadata(archive_path: Path) -> Dataset:
    """Read optional sidecar ``<name>.json`` metadata next to a ``.npz`` corpus archive."""
    name = archive_path.stem
    meta_path = archive_path.with_suffix(".json")
    raw: dict[str, object] = {}
    if meta_path.is_file():
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded
    title = str(raw.get("title") or name.replace("_", " ").replace("-", " ").title())
    phase_word = str(raw.get("phase_word") or "phase")
    action_meaning = str(raw.get("action_meaning") or "one annotated action in view")
    outside = raw.get("outside_phase")
    outside_phase = str(outside) if isinstance(outside, str) and outside.strip() else None
    phases_in_sequence = bool(raw.get("phases_in_sequence", True))
    return Dataset(
        name=name,
        title=title,
        phase_word=phase_word,
        action_meaning=action_meaning,
        outside_phase=outside_phase,
        phases_in_sequence=phases_in_sequence,
        description=str(raw.get("description") or ""),
        license=str(raw.get("license") or ""),
        citation=str(raw.get("citation") or ""),
        source_url=str(raw.get("source_url") or ""),
    )


def discover_datasets(corpora_dir: Path) -> dict[str, tuple[Dataset, Path]]:
    """Find every ``*.npz`` corpus archive inside ``corpora_dir``."""
    if not corpora_dir.is_dir():
        return {}
    found: dict[str, tuple[Dataset, Path]] = {}
    for archive_path in sorted(corpora_dir.glob("*.npz")):
        dataset = load_dataset_metadata(archive_path)
        found[dataset.name] = (dataset, archive_path)
    return found
