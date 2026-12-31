"""Load a packaged corpus and expose it as arrays and tables.

Time is measured in whole seconds from the start of a procedure. A clip is the
half-open range ``[start, end)``, so its duration is ``end - start``.

Every second carries one workflow label, called a phase here whatever the
dataset calls it, and any number of actions. An action class is one
combination of the components a dataset annotates: instrument, verb, and
target in CholecT50, the instrument alone in PitVis.
"""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from surgery_mcp.corpus.datasets import Dataset, UnknownDatasetError, discover_datasets

# Two runs of the same action separated by at most this many seconds are
# treated as one continuous action; at 1 fps shorter gaps are mostly occlusion.
ACTION_GAP_SECONDS = 2

# Everything a dataset may annotate about an action, in the order the components are named.
COMPONENT_NAMES = ("instrument", "verb", "target")

# The verb annotated when an instrument is in view without acting on anything.
IDLE_VERB = "null_verb"

OUTSIDE_SPAN_COLUMNS = ["video_id", "start", "end", "duration", "phase_before", "phase_after"]


class UnknownNameError(ValueError):
    """Raised when a video, phase, or action component name does not exist."""


@dataclass(frozen=True)
class Vocabulary:
    """Names used by the annotations.

    Attributes:
        components: What the dataset annotates about an action, in the order of ``COMPONENT_NAMES``.
        names_by_component: Names of every annotated component; position equals id.
        phases: Phase names; position equals phase id.
        action_components: Array of shape ``(actions, components)`` holding the id of each
            component of every action class.
    """

    components: tuple[str, ...]
    names_by_component: dict[str, tuple[str, ...]]
    phases: tuple[str, ...]
    action_components: np.ndarray

    @cached_property
    def actions(self) -> tuple[str, ...]:
        """Action names, the names of an action's components joined by commas; position equals action id.

        ``grasper,retract,gallbladder`` where instrument, verb, and target are annotated, ``suction``
        where only the instrument is.
        """
        return tuple(
            ",".join(
                self.names_by_component[component][component_id]
                for component, component_id in zip(self.components, component_ids, strict=True)
            )
            for component_ids in self.action_components
        )

    @property
    def instruments(self) -> tuple[str, ...]:
        """Instrument names; position equals instrument id."""
        return self.names("instrument")

    @property
    def verbs(self) -> tuple[str, ...]:
        """Verb names; position equals verb id."""
        return self.names("verb")

    @property
    def targets(self) -> tuple[str, ...]:
        """Target (anatomy) names; position equals target id."""
        return self.names("target")

    def names(self, component: str) -> tuple[str, ...]:
        """Return the names of one component of an action.

        Args:
            component: One of ``COMPONENT_NAMES``.

        Returns:
            The names for that component, ordered by id.

        Raises:
            UnknownNameError: If the dataset does not annotate the component.
        """
        if component not in self.names_by_component:
            annotated = ", ".join(self.components)
            raise UnknownNameError(f"these annotations have no {component}; an action is described by: {annotated}")
        return self.names_by_component[component]

    def component_id(self, component: str, name: str) -> int:
        """Look up the id of an instrument, verb, or target.

        Args:
            component: One of ``COMPONENT_NAMES``.
            name: Name to look up.

        Returns:
            The id of the name within its component.

        Raises:
            UnknownNameError: If the dataset does not annotate the component, or the name is not one of its names.
        """
        names = self.names(component)
        if name not in names:
            raise UnknownNameError(f"unknown {component} '{name}'; valid values: {', '.join(names)}")
        return names.index(name)

    def action_component_ids(self, component: str) -> np.ndarray:
        """Return one component of every action class.

        Args:
            component: One of ``COMPONENT_NAMES``.

        Returns:
            The id of that component for each action class.

        Raises:
            UnknownNameError: If the dataset does not annotate the component.
        """
        self.names(component)
        return self.action_components[:, self.components.index(component)]

    def phase_id(self, name: str) -> int:
        """Look up the id of a phase.

        Args:
            name: Phase name.

        Returns:
            The phase id.

        Raises:
            UnknownNameError: If the phase does not exist.
        """
        if name not in self.phases:
            raise UnknownNameError(f"unknown phase '{name}'; valid values: {', '.join(self.phases)}")
        return self.phases.index(name)


def find_runs(mask: np.ndarray, max_gap: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Find runs of consecutive true values.

    Args:
        mask: One-dimensional boolean array.
        max_gap: Runs separated by at most this many false values are merged.

    Returns:
        Two integer arrays ``(starts, ends)`` describing half-open runs.
    """
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts, ends = edges[0::2], edges[1::2]
    if max_gap > 0 and len(starts) > 1:
        is_separate = (starts[1:] - ends[:-1]) > max_gap
        starts = np.concatenate([starts[:1], starts[1:][is_separate]])
        ends = np.concatenate([ends[:-1][is_separate], ends[-1:]])
    return starts, ends


def find_constant_runs(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split an array into runs of one repeated value.

    Args:
        values: One-dimensional array.

    Returns:
        Two integer arrays ``(starts, ends)`` describing the half-open runs, which together cover the array.
    """
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    bounds = np.concatenate([[0], changes, [len(values)]])
    return bounds[:-1], bounds[1:]


def dominant_value(values: np.ndarray) -> int:
    """Return the most frequent value in a non-empty integer array.

    Args:
        values: One-dimensional array of small non-negative integers.

    Returns:
        The most frequent value; the smallest one wins a tie.
    """
    return int(np.bincount(values).argmax())


class Corpus:
    """All annotated procedures of one dataset.

    Attributes:
        dataset: The dataset the procedures belong to.
        vocabulary: Names used by the annotations.
        video_ids: Procedure ids such as ``VID01``, in numeric order.
        phase_by_video: Phase id for every second of each procedure.
        count_by_video: Number of instances of every action class in every
            second of each procedure, shape ``(seconds, actions)``.
    """

    def __init__(self, dataset: Dataset, archive_path: Path):
        """Load the corpus archive of a dataset.

        Args:
            dataset: Dataset metadata.
            archive_path: Path to the packaged ``.npz`` corpus archive.

        Raises:
            ValueError: If the dataset's label for seconds outside the operation is not a phase of the archive.
        """
        self.dataset = dataset
        self.archive_path = archive_path
        with np.load(archive_path, allow_pickle=False) as archive:
            components = tuple(archive["components"].tolist())
            self.vocabulary = Vocabulary(
                components=components,
                names_by_component={
                    component: tuple(archive[f"{component}_names"].tolist()) for component in components
                },
                phases=tuple(archive["phase_names"].tolist()),
                action_components=archive["action_components"].astype(np.int64),
            )
            self.video_ids: tuple[str, ...] = tuple(archive["video_ids"].tolist())
            offsets = archive["video_offsets"]
            phase_by_second = archive["phase_by_second"]
            count_by_second = archive["action_count_by_second"]

        if dataset.outside_phase is not None and dataset.outside_phase not in self.vocabulary.phases:
            raise ValueError(f"the {dataset.title} archive has no phase '{dataset.outside_phase}'")

        bounds_by_video = {
            video_id: (int(offsets[position]), int(offsets[position + 1]))
            for position, video_id in enumerate(self.video_ids)
        }
        self.phase_by_video: dict[str, np.ndarray] = {
            video_id: phase_by_second[start:end].astype(np.int64) for video_id, (start, end) in bounds_by_video.items()
        }
        self.count_by_video: dict[str, np.ndarray] = {
            video_id: count_by_second[start:end] for video_id, (start, end) in bounds_by_video.items()
        }

    @cached_property
    def outside_phase_id(self) -> int | None:
        """Id of the label for seconds outside the operation; ``None`` when the dataset has no such seconds."""
        outside_phase = self.dataset.outside_phase
        return None if outside_phase is None else self.vocabulary.phases.index(outside_phase)

    @cached_property
    def operative_phases(self) -> tuple[str, ...]:
        """The phases of the operation itself: every phase but the label for seconds outside it."""
        return tuple(phase for phase in self.vocabulary.phases if phase != self.dataset.outside_phase)

    @cached_property
    def is_operative_by_video(self) -> dict[str, np.ndarray]:
        """Whether each second belongs to a phase of the operation itself, per procedure."""
        if self.outside_phase_id is None:
            return {video_id: np.ones(len(phases), dtype=bool) for video_id, phases in self.phase_by_video.items()}
        return {video_id: phases != self.outside_phase_id for video_id, phases in self.phase_by_video.items()}

    @cached_property
    def presence_by_video(self) -> dict[str, np.ndarray]:
        """Whether each action class is active in each second, per procedure."""
        return {video_id: counts > 0 for video_id, counts in self.count_by_video.items()}

    @cached_property
    def duration_by_video(self) -> dict[str, int]:
        """Length of each procedure in seconds."""
        return {video_id: len(phases) for video_id, phases in self.phase_by_video.items()}

    @cached_property
    def total_seconds(self) -> int:
        """Total annotated seconds across all procedures."""
        return sum(self.duration_by_video.values())

    @cached_property
    def phase_seconds_by_video(self) -> dict[str, np.ndarray]:
        """Seconds labelled with every phase in each procedure; zero where a phase is absent."""
        phase_count = len(self.vocabulary.phases)
        return {
            video_id: np.bincount(phases, minlength=phase_count) for video_id, phases in self.phase_by_video.items()
        }

    @cached_property
    def activity_seconds_by_video(self) -> dict[str, np.ndarray]:
        """Seconds every action is active in every phase of each procedure, shape ``(phases, actions)``."""
        phase_ids = range(len(self.vocabulary.phases))
        return {
            video_id: np.stack(
                [presence[self.phase_by_video[video_id] == phase_id].sum(axis=0) for phase_id in phase_ids]
            )
            for video_id, presence in self.presence_by_video.items()
        }

    def require_video(self, video_id: str) -> str:
        """Validate a procedure id.

        Args:
            video_id: Candidate id such as ``VID01``.

        Returns:
            The same id.

        Raises:
            UnknownNameError: If the procedure does not exist.
        """
        if video_id not in self.phase_by_video:
            raise UnknownNameError(f"unknown video '{video_id}'; valid ids: {', '.join(self.video_ids)}")
        return video_id

    def require_clip(self, video_id: str, start: int, end: int) -> tuple[int, int]:
        """Validate a clip range against the length of its procedure.

        Args:
            video_id: Procedure id.
            start: First second of the clip.
            end: Second after the last second of the clip.

        Returns:
            The validated ``(start, end)`` pair.

        Raises:
            UnknownNameError: If the procedure does not exist.
            ValueError: If the range is empty or outside the procedure.
        """
        duration = self.duration_by_video[self.require_video(video_id)]
        if not 0 <= start < end <= duration:
            raise ValueError(f"clip {start}-{end} is not inside {video_id}, which runs from 0 to {duration} seconds")
        return start, end

    def require_operative_phase(self, phase: str) -> int:
        """Validate the name of a phase of the operation itself.

        Args:
            phase: Candidate phase name.

        Returns:
            The phase id.

        Raises:
            UnknownNameError: If the phase does not exist.
            ValueError: If it is the label for seconds outside the operation.
        """
        phase_id = self.vocabulary.phase_id(phase)
        if phase_id == self.outside_phase_id:
            phase_word = self.dataset.phase_word
            raise ValueError(f"{phase} is not a {phase_word}; choose one of: {', '.join(self.operative_phases)}")
        return phase_id

    def sort_by_video(self, row_df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Sort rows by procedure, in corpus order, and then by further columns.

        Args:
            row_df: A table with a ``video_id`` column.
            columns: Columns to sort by within each procedure.

        Returns:
            The sorted table with a fresh index.
        """
        video_rank = {video_id: rank for rank, video_id in enumerate(self.video_ids)}
        return row_df.sort_values(
            ["video_id", *columns],
            key=lambda column: column.map(video_rank) if column.name == "video_id" else column,
            ignore_index=True,
        )

    @cached_property
    def phase_span_df(self) -> pd.DataFrame:
        """One row per stretch of a phase, in the order the stretches come.

        A stretch lasts until another phase begins. Seconds outside the
        operation do not end it: where a dataset has such seconds, a stretch
        may hold some, and ``outside_seconds`` counts them. Those before the
        first phase and after the last belong to no stretch.
        """
        phase_names = np.array(self.vocabulary.phases)
        has_outside = self.outside_phase_id is not None
        span_frames = []
        for video_id, phases in self.phase_by_video.items():
            operative_seconds = np.flatnonzero(self.is_operative_by_video[video_id])
            first_positions, end_positions = find_constant_runs(phases[operative_seconds])
            starts = operative_seconds[first_positions]
            ends = operative_seconds[end_positions - 1] + 1
            span_df = pd.DataFrame({"video_id": video_id, "phase": phase_names[phases[starts]], "start": starts})
            span_df["end"] = ends
            span_df["duration"] = ends - starts
            if has_outside:
                span_df["outside_seconds"] = (ends - starts) - (end_positions - first_positions)
            span_frames.append(span_df)
        return pd.concat(span_frames, ignore_index=True)

    @cached_property
    def outside_span_df(self) -> pd.DataFrame:
        """One row per uninterrupted stretch outside the operation, with the phases on either side.

        ``phase_before`` is missing for a stretch that opens the recording and
        ``phase_after`` for one that closes it. The table is empty for a
        dataset in which every second belongs to a phase.
        """
        if self.outside_phase_id is None:
            return pd.DataFrame(columns=OUTSIDE_SPAN_COLUMNS)
        phase_names = self.vocabulary.phases
        span_records = []
        for video_id, phases in self.phase_by_video.items():
            starts, ends = find_runs(phases == self.outside_phase_id)
            span_records.extend(
                {
                    "video_id": video_id,
                    "start": int(start),
                    "end": int(end),
                    "duration": int(end - start),
                    "phase_before": phase_names[phases[start - 1]] if start > 0 else None,
                    "phase_after": phase_names[phases[end]] if end < len(phases) else None,
                }
                for start, end in zip(starts, ends, strict=True)
            )
        return pd.DataFrame.from_records(span_records, columns=OUTSIDE_SPAN_COLUMNS)

    @cached_property
    def action_span_df(self) -> pd.DataFrame:
        """One row per continuous action: an action class held without a gap longer than two seconds."""
        vocabulary = self.vocabulary
        action_records = []
        for video_id, presence in self.presence_by_video.items():
            phases = self.phase_by_video[video_id]
            for action_id in np.flatnonzero(presence.any(axis=0)):
                component_names = {
                    component: vocabulary.names(component)[component_id]
                    for component, component_id in zip(
                        vocabulary.components, vocabulary.action_components[action_id], strict=True
                    )
                }
                starts, ends = find_runs(presence[:, action_id], max_gap=ACTION_GAP_SECONDS)
                action_records.extend(
                    {
                        "video_id": video_id,
                        "start": int(start),
                        "end": int(end),
                        **component_names,
                        "action": vocabulary.actions[action_id],
                        "phase": vocabulary.phases[dominant_value(phases[start:end])],
                    }
                    for start, end in zip(starts, ends, strict=True)
                )
        action_span_df = pd.DataFrame.from_records(action_records)
        action_span_df["duration"] = action_span_df["end"] - action_span_df["start"]
        return self.sort_by_video(action_span_df, ["start", "action"])

    @cached_property
    def second_action_df(self) -> pd.DataFrame:
        """One row per active action class per second."""
        vocabulary = self.vocabulary
        frames = []
        for video_id, counts in self.count_by_video.items():
            seconds, action_ids = np.nonzero(counts)
            component_columns = {
                component: np.array(vocabulary.names(component))[vocabulary.action_component_ids(component)[action_ids]]
                for component in vocabulary.components
            }
            frames.append(
                pd.DataFrame(
                    {
                        "video_id": video_id,
                        "second": seconds,
                        "phase": np.array(vocabulary.phases)[self.phase_by_video[video_id][seconds]],
                        **component_columns,
                        "action": np.array(vocabulary.actions)[action_ids],
                        "instances": counts[seconds, action_ids],
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    @cached_property
    def second_phase_df(self) -> pd.DataFrame:
        """One row per second of every procedure, including seconds with no action."""
        frames = [
            pd.DataFrame(
                {
                    "video_id": video_id,
                    "second": np.arange(len(phases)),
                    "phase": np.array(self.vocabulary.phases)[phases],
                    "active_actions": self.presence_by_video[video_id].sum(axis=1),
                }
            )
            for video_id, phases in self.phase_by_video.items()
        ]
        return pd.concat(frames, ignore_index=True)

    @cached_property
    def video_summary_df(self) -> pd.DataFrame:
        """One row per procedure with its duration, the seconds labelled with each phase, and its action count."""
        phase_columns = [f"{phase}_seconds" for phase in self.vocabulary.phases]
        phase_seconds_df = pd.DataFrame(
            [self.phase_seconds_by_video[video_id] for video_id in self.video_ids],
            index=pd.Index(self.video_ids, name="video_id"),
            columns=phase_columns,
        )
        video_summary_df = pd.DataFrame(
            {
                "video_id": list(self.video_ids),
                "duration": [self.duration_by_video[video_id] for video_id in self.video_ids],
            }
        ).set_index("video_id")
        video_summary_df = video_summary_df.join(phase_seconds_df)
        video_summary_df["actions"] = self.action_span_df.groupby("video_id").size()
        return video_summary_df.reset_index()


def load_corpus(corpora_dir: Path, dataset_name: str) -> Corpus:
    """Load one dataset's corpus from ``corpora_dir``.

    Args:
        corpora_dir: Directory containing ``<name>.npz`` (and optional ``<name>.json``) files.
        dataset_name: Dataset id (the ``.npz`` file stem).

    Returns:
        Loaded ``Corpus``.

    Raises:
        UnknownDatasetError: If ``dataset_name`` is not present in ``corpora_dir``.
    """
    discovered = discover_datasets(corpora_dir)
    if dataset_name not in discovered:
        valid = ", ".join(discovered) or "(none)"
        raise UnknownDatasetError(f"unknown dataset '{dataset_name}'; valid values: {valid}")
    dataset, archive_path = discovered[dataset_name]
    return Corpus(dataset, archive_path)


def load_all_corpora(corpora_dir: Path) -> dict[str, Corpus]:
    """Load every ``*.npz`` corpus found in ``corpora_dir``."""
    return {
        name: Corpus(dataset, archive_path) for name, (dataset, archive_path) in discover_datasets(corpora_dir).items()
    }
