"""Find clips whose annotations match an action pattern."""

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from surgery_mcp.corpus.store import (
    ACTION_GAP_SECONDS,
    COMPONENT_NAMES,
    Corpus,
    Vocabulary,
    dominant_value,
    find_runs,
)

ClipOrder = Literal["longest", "earliest"]

CLIP_MATCH_COLUMNS = ["video_id", "start", "end", "duration", "phase", "actions"]


class ActionPattern(BaseModel):
    """A partial action; a component left empty matches anything.

    Attributes:
        instrument: Instrument name, or ``None`` for any instrument.
        verb: Verb name, or ``None`` for any verb.
        target: Target name, or ``None`` for any target.
    """

    instrument: str | None = None
    verb: str | None = None
    target: str | None = None

    def action_mask(self, vocabulary: Vocabulary) -> np.ndarray:
        """Select the action classes this pattern matches.

        Args:
            vocabulary: Names used by the annotations.

        Returns:
            Boolean array with one entry per action class.

        Raises:
            UnknownNameError: If a component is not annotated, or its name is not in the vocabulary.
        """
        mask = np.ones(len(vocabulary.action_components), dtype=bool)
        for component in COMPONENT_NAMES:
            name = getattr(self, component)
            if name is not None:
                mask &= vocabulary.action_component_ids(component) == vocabulary.component_id(component, name)
        return mask


def top_actions(corpus: Corpus, video_id: str, start: int, end: int, limit: int = 3) -> list[dict]:
    """List the actions that occupy most of a clip.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.
        start: First second of the clip.
        end: Second after the last second of the clip.
        limit: Maximum number of actions to return.

    Returns:
        Records with the action name and the share of clip seconds it is active,
        most active first.
    """
    active_seconds = corpus.presence_by_video[video_id][start:end].sum(axis=0)
    ranked_ids = np.argsort(-active_seconds, kind="stable")[:limit]
    shares = active_seconds / (end - start)
    return [
        {"action": corpus.vocabulary.actions[action_id], "share": round(float(shares[action_id]), 2)}
        for action_id in ranked_ids
        if active_seconds[action_id] > 0
    ]


def dominant_phase(corpus: Corpus, video_id: str, start: int, end: int) -> str:
    """Return the phase that covers most of a clip.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.
        start: First second of the clip.
        end: Second after the last second of the clip.

    Returns:
        The phase name.
    """
    return corpus.vocabulary.phases[dominant_value(corpus.phase_by_video[video_id][start:end])]


def co_occurrence_seconds(corpus: Corpus, video_id: str, first_mask: np.ndarray, second_mask: np.ndarray) -> np.ndarray:
    """Mark seconds where two patterns are satisfied by two different instances.

    A single instance that happens to match both patterns does not count: there
    must be two distinct action classes, or two instances of a shared class.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.
        first_mask: Action classes matching the first pattern.
        second_mask: Action classes matching the second pattern.

    Returns:
        Boolean array with one entry per second.
    """
    presence = corpus.presence_by_video[video_id]
    counts = corpus.count_by_video[video_id]
    shared_mask = first_mask & second_mask
    first_classes = presence[:, first_mask].sum(axis=1)
    second_classes = presence[:, second_mask].sum(axis=1)
    shared_classes = presence[:, shared_mask].sum(axis=1)
    distinct_classes = first_classes + second_classes - shared_classes
    has_repeated_instance = counts[:, shared_mask].max(axis=1, initial=0) >= 2
    return (first_classes >= 1) & (second_classes >= 1) & ((distinct_classes >= 2) | has_repeated_instance)


def merge_overlapping(clips: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge clips that overlap or touch.

    Args:
        clips: ``(start, end)`` pairs in any order.

    Returns:
        Disjoint clips ordered by start.
    """
    merged: list[tuple[int, int]] = []
    for start, end in sorted(clips):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def search_clips(
    corpus: Corpus,
    pattern: ActionPattern,
    together_with: ActionPattern | None = None,
    then: ActionPattern | None = None,
    within_seconds: int = 30,
    phase: str | None = None,
    video_ids: list[str] | None = None,
    min_duration: int = 1,
    order: ClipOrder = "longest",
) -> pd.DataFrame:
    """Find every clip where an action pattern occurs.

    Args:
        corpus: The annotated procedures.
        pattern: The action pattern that must be active.
        together_with: A second pattern that must be active in the same second,
            carried out by a different instrument instance.
        then: A pattern that must begin after ``pattern`` begins and no later than
            ``within_seconds`` after it ends; the clip then spans both.
        within_seconds: Longest allowed pause before ``then`` begins.
        phase: Restrict matches to seconds in this phase.
        video_ids: Restrict the search to these procedures.
        min_duration: Shortest clip to keep, in seconds.
        order: ``longest`` sorts by duration, ``earliest`` by procedure and time.

    Returns:
        A table with one row per clip: ``video_id``, ``start``, ``end``,
        ``duration``, ``phase``, and ``actions`` (matched action names, most
        active first).

    Raises:
        UnknownNameError: If a video, phase, or component name does not exist.
    """
    vocabulary = corpus.vocabulary
    pattern_mask = pattern.action_mask(vocabulary)
    together_mask = together_with.action_mask(vocabulary) if together_with else None
    then_mask = then.action_mask(vocabulary) if then else None
    phase_id = vocabulary.phase_id(phase) if phase else None
    searched_ids = [corpus.require_video(video_id) for video_id in video_ids] if video_ids else corpus.video_ids

    reported_mask = pattern_mask.copy()
    for extra_mask in (together_mask, then_mask):
        if extra_mask is not None:
            reported_mask |= extra_mask

    clip_records = []
    for video_id in searched_ids:
        presence = corpus.presence_by_video[video_id]
        if together_mask is None:
            matching_seconds = presence[:, pattern_mask].any(axis=1)
        else:
            matching_seconds = co_occurrence_seconds(corpus, video_id, pattern_mask, together_mask)
        if phase_id is not None:
            matching_seconds &= corpus.phase_by_video[video_id] == phase_id

        starts, ends = find_runs(matching_seconds, max_gap=ACTION_GAP_SECONDS)
        clips = list(zip(starts.tolist(), ends.tolist(), strict=True))

        if then_mask is not None:
            then_starts, then_ends = find_runs(presence[:, then_mask].any(axis=1), max_gap=ACTION_GAP_SECONDS)
            sequences = []
            for start, end in clips:
                following = int(np.searchsorted(then_starts, start, side="right"))
                if following < len(then_starts) and then_starts[following] <= end + within_seconds:
                    sequences.append((start, max(end, int(then_ends[following]))))
            clips = merge_overlapping(sequences)

        for start, end in clips:
            if end - start < min_duration:
                continue
            active_seconds = presence[start:end].sum(axis=0) * reported_mask
            ranked_ids = [
                action_id for action_id in np.argsort(-active_seconds, kind="stable") if active_seconds[action_id] > 0
            ]
            clip_records.append(
                {
                    "video_id": video_id,
                    "start": start,
                    "end": end,
                    "duration": end - start,
                    "phase": dominant_phase(corpus, video_id, start, end),
                    "actions": [vocabulary.actions[action_id] for action_id in ranked_ids],
                }
            )

    clip_match_df = pd.DataFrame.from_records(clip_records, columns=CLIP_MATCH_COLUMNS)
    video_rank = {video_id: rank for rank, video_id in enumerate(corpus.video_ids)}
    clip_match_df["video_rank"] = clip_match_df["video_id"].map(video_rank)
    sort_keys = ["duration", "video_rank", "start"] if order == "longest" else ["video_rank", "start"]
    ascending = [False, True, True] if order == "longest" else [True, True]
    return clip_match_df.sort_values(sort_keys, ascending=ascending, ignore_index=True).drop(columns="video_rank")
