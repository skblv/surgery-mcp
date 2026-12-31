"""Summaries of the annotations: aggregate statistics, procedure overviews, and timelines."""

from typing import Literal

import numpy as np
import pandas as pd

from surgery_mcp.corpus.search import ActionPattern
from surgery_mcp.corpus.store import COMPONENT_NAMES, Corpus, find_constant_runs, find_runs

GroupKey = Literal["video", "phase", "instrument", "verb", "target", "action"]
Measure = Literal["seconds", "actions", "videos", "mean_action_seconds", "share_of_time"]

GROUP_COLUMNS: dict[str, str] = {
    "video": "video_id",
    "phase": "phase",
    "instrument": "instrument",
    "verb": "verb",
    "target": "target",
    "action": "action",
}

ACTION_GROUP_KEYS = (*COMPONENT_NAMES, "action")

# Above this many rows a timeline is summarised instead of listed in full.
MAX_TIMELINE_ACTIONS = 60


def select_rows(
    row_df: pd.DataFrame,
    pattern: ActionPattern | None,
    phase: str | None,
    video_ids: list[str] | None,
) -> pd.DataFrame:
    """Keep the rows that match an action pattern, a phase, and a set of procedures.

    Args:
        row_df: A table with ``video_id`` and ``phase`` columns, and component
            columns when a pattern is given.
        pattern: Action pattern to keep, or ``None`` for everything.
        phase: Phase to keep, or ``None`` for every phase.
        video_ids: Procedures to keep, or ``None`` for all of them.

    Returns:
        The matching rows.
    """
    is_kept = np.ones(len(row_df), dtype=bool)
    if pattern is not None:
        for component in COMPONENT_NAMES:
            name = getattr(pattern, component)
            if name is not None:
                is_kept &= (row_df[component] == name).to_numpy()
    if phase is not None:
        is_kept &= (row_df["phase"] == phase).to_numpy()
    if video_ids is not None:
        is_kept &= row_df["video_id"].isin(video_ids).to_numpy()
    return row_df[is_kept]


def overlapping_spans(span_df: pd.DataFrame, video_id: str, start: int, end: int) -> pd.DataFrame:
    """Keep the spans of one procedure that overlap a range.

    Args:
        span_df: A table with ``video_id``, ``start``, and ``end`` columns.
        video_id: Procedure id.
        start: First second of the range.
        end: Second after the last second of the range.

    Returns:
        The overlapping rows, not cut to the range.
    """
    return span_df[(span_df["video_id"] == video_id) & (span_df["end"] > start) & (span_df["start"] < end)]


def aggregate(
    corpus: Corpus,
    group_by: list[GroupKey],
    measure: Measure = "seconds",
    pattern: ActionPattern | None = None,
    phase: str | None = None,
    video_ids: list[str] | None = None,
    limit: int = 20,
    ascending: bool = False,
) -> pd.DataFrame:
    """Aggregate annotated activity over one or two groupings.

    Measures:
        seconds: Seconds during which matching activity is annotated. Without an
            action grouping or pattern this is simply elapsed time.
        actions: Number of continuous actions (uninterrupted runs of one action class).
        videos: Number of procedures in which the activity occurs.
        mean_action_seconds: Average length of a continuous action.
        share_of_time: ``seconds`` divided by elapsed time, so groups of
            different size are comparable. For activity, elapsed time is that
            of the group's procedure and phase when those are grouping keys,
            otherwise of everything selected. For ``video`` with ``phase`` it
            is the length of the procedure.

    Args:
        corpus: The annotated procedures.
        group_by: One or two of ``video``, ``phase``, ``action``, and the
            components the dataset annotates (``instrument``, ``verb``, ``target``).
        measure: What to compute for every group.
        pattern: Only count activity that matches this action pattern.
        phase: Only count activity in this phase.
        video_ids: Only count these procedures.
        limit: Maximum number of groups to return.
        ascending: Return the smallest groups first instead of the largest.

    Returns:
        A table with one row per group, the grouping columns followed by a
        column named after the measure.

    Raises:
        UnknownNameError: If a procedure, phase, or component name does not exist,
            or a grouping key is a component the dataset does not annotate.
        ValueError: If ``group_by`` is empty, repeats a key, or has more than two keys.
    """
    if not 1 <= len(group_by) <= 2 or len(set(group_by)) != len(group_by):
        raise ValueError("group_by takes one or two different keys")
    vocabulary = corpus.vocabulary
    for key in group_by:
        if key in COMPONENT_NAMES:
            vocabulary.names(key)
    if pattern is not None:
        pattern.action_mask(vocabulary)
    if phase is not None:
        vocabulary.phase_id(phase)
    if video_ids is not None:
        video_ids = [corpus.require_video(video_id) for video_id in video_ids]

    group_columns = [GROUP_COLUMNS[key] for key in group_by]
    uses_actions = pattern is not None or any(key in ACTION_GROUP_KEYS for key in group_by)
    elapsed_df = select_rows(corpus.second_phase_df, None, phase, video_ids)

    if measure in ("actions", "mean_action_seconds"):
        action_df = select_rows(corpus.action_span_df, pattern, phase, video_ids)
        durations = action_df.groupby(group_columns)["duration"]
        values = durations.size() if measure == "actions" else durations.mean().round(1)
        group_measure_df = values.rename(measure).reset_index()
    else:
        if uses_actions:
            second_df = select_rows(corpus.second_action_df, pattern, phase, video_ids)
            distinct_columns = list(dict.fromkeys(["video_id", "second", *group_columns]))
            counted_df = second_df.drop_duplicates(distinct_columns)
            context_columns = [column for column in group_columns if column in ("video_id", "phase")]
        else:
            counted_df = elapsed_df
            context_columns = ["video_id"] if len(group_columns) == 2 else []

        if measure == "videos":
            procedure_df = counted_df[list(dict.fromkeys(["video_id", *group_columns]))].drop_duplicates()
            group_measure_df = procedure_df.groupby(group_columns).size().rename(measure).reset_index()
        else:
            group_measure_df = counted_df.groupby(group_columns).size().rename("seconds").reset_index()

        if measure == "share_of_time":
            if context_columns:
                context_elapsed_df = elapsed_df.groupby(context_columns).size().rename("elapsed").reset_index()
                group_measure_df = group_measure_df.merge(
                    context_elapsed_df, on=context_columns, how="left", validate="many_to_one"
                )
            else:
                group_measure_df["elapsed"] = len(elapsed_df)
            group_measure_df[measure] = (group_measure_df["seconds"] / group_measure_df["elapsed"]).round(4)
            group_measure_df = group_measure_df.drop(columns=["seconds", "elapsed"])

    group_measure_df = group_measure_df.sort_values(measure, ascending=ascending, kind="stable", ignore_index=True)
    return group_measure_df.head(limit)


def video_summary(corpus: Corpus, video_id: str) -> dict:
    """Summarise one procedure.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.

    Returns:
        The procedure's duration, the stretches of its phases in order with
        their time ranges, the time spent outside the operation where the
        dataset has such time (under the name of that label), the share of
        the operation with no instrument annotated, how long every instrument
        is annotated, and its most active actions.

    Raises:
        UnknownNameError: If the procedure does not exist.
    """
    corpus.require_video(video_id)
    vocabulary = corpus.vocabulary
    presence = corpus.presence_by_video[video_id]
    span_df = corpus.phase_span_df[corpus.phase_span_df["video_id"] == video_id]
    summary = {
        "video_id": video_id,
        "duration": corpus.duration_by_video[video_id],
        "phases": [
            {"phase": span.phase, "start": int(span.start), "end": int(span.end)} for span in span_df.itertuples()
        ],
    }
    outside_phase = corpus.dataset.outside_phase
    if outside_phase is not None:
        outside_df = corpus.outside_span_df[corpus.outside_span_df["video_id"] == video_id]
        summary[outside_phase] = {"seconds": int(outside_df["duration"].sum()), "stretches": len(outside_df)}

    instrument_ids = vocabulary.action_component_ids("instrument")
    instrument_seconds = {
        instrument: int(presence[:, instrument_ids == instrument_id].any(axis=1).sum())
        for instrument_id, instrument in enumerate(vocabulary.instruments)
    }
    active_seconds = presence.sum(axis=0)
    ranked_ids = [
        action_id for action_id in np.argsort(-active_seconds, kind="stable")[:8] if active_seconds[action_id]
    ]
    has_instrument = presence[corpus.is_operative_by_video[video_id]].any(axis=1)
    return {
        **summary,
        "no_instrument_share": round(float((~has_instrument).mean()), 2),
        "actions": int((corpus.action_span_df["video_id"] == video_id).sum()),
        "instrument_seconds": {name: seconds for name, seconds in instrument_seconds.items() if seconds},
        "top_actions": [
            {"action": vocabulary.actions[action_id], "seconds": int(active_seconds[action_id])}
            for action_id in ranked_ids
        ],
    }


def timeline(corpus: Corpus, video_id: str, start: int = 0, end: int | None = None) -> dict:
    """Describe what happens in a procedure, or part of it, in order.

    Short ranges list every continuous action. Long ranges would be too large
    to read, so they are summarised phase by phase instead.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.
        start: First second of the range.
        end: Second after the last second of the range; defaults to the end of the procedure.

    Returns:
        The stretches of phases that overlap the range, the stretches outside
        the operation where the dataset has such time (under the name of that
        label), and either ``actions`` (every continuous action, cut to the
        range) or ``phase_summaries`` (the most active actions of each stretch
        of a phase).

    Raises:
        UnknownNameError: If the procedure does not exist.
        ValueError: If the range is not inside the procedure.
    """
    corpus.require_video(video_id)
    end = corpus.duration_by_video[video_id] if end is None else end
    start, end = corpus.require_clip(video_id, start, end)
    vocabulary = corpus.vocabulary
    presence = corpus.presence_by_video[video_id]

    phases = [
        {"phase": span.phase, "start": max(int(span.start), start), "end": min(int(span.end), end)}
        for span in overlapping_spans(corpus.phase_span_df, video_id, start, end).itertuples()
    ]
    report = {"video_id": video_id, "start": start, "end": end, "phases": phases}
    outside_phase = corpus.dataset.outside_phase
    if outside_phase is not None:
        report[outside_phase] = [
            {"start": max(int(span.start), start), "end": min(int(span.end), end)}
            for span in overlapping_spans(corpus.outside_span_df, video_id, start, end).itertuples()
        ]

    action_df = overlapping_spans(corpus.action_span_df, video_id, start, end)
    if len(action_df) <= MAX_TIMELINE_ACTIONS:
        report["actions"] = [
            {"action": action.action, "start": max(int(action.start), start), "end": min(int(action.end), end)}
            for action in action_df.sort_values(["start", "end"]).itertuples()
        ]
        return report

    summaries = []
    for span in phases:
        active_seconds = presence[span["start"] : span["end"]].sum(axis=0)
        ranked_ids = [
            action_id for action_id in np.argsort(-active_seconds, kind="stable")[:5] if active_seconds[action_id]
        ]
        summaries.append(
            {
                **span,
                "top_actions": [
                    {"action": vocabulary.actions[action_id], "seconds": int(active_seconds[action_id])}
                    for action_id in ranked_ids
                ],
            }
        )
    report["phase_summaries"] = summaries
    report["note"] = f"{len(action_df)} actions in this range; request a shorter range to list each one"
    return report


def player_tracks(corpus: Corpus, video_id: str) -> dict:
    """Build the per-procedure data the video player draws under its scrubber.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.

    Returns:
        The procedure's duration; ``phases``, the label of every second as
        ``[start, end, phase_id]`` runs that cover the procedure;
        ``phase_spans``, the stretches of its phases in the same form, each
        lasting until another phase begins; and every uninterrupted run of an
        action as ``[start, end, action_id]`` rows.

    Raises:
        UnknownNameError: If the procedure does not exist.
    """
    corpus.require_video(video_id)
    vocabulary = corpus.vocabulary
    presence = corpus.presence_by_video[video_id]
    phases = corpus.phase_by_video[video_id]
    span_df = corpus.phase_span_df[corpus.phase_span_df["video_id"] == video_id]

    actions = []
    for action_id in np.flatnonzero(presence.any(axis=0)):
        starts, ends = find_runs(presence[:, action_id])
        actions.extend([int(start), int(end), int(action_id)] for start, end in zip(starts, ends, strict=True))
    actions.sort()

    return {
        "video_id": video_id,
        "duration": corpus.duration_by_video[video_id],
        "phases": [
            [int(start), int(end), int(phases[start])] for start, end in zip(*find_constant_runs(phases), strict=True)
        ],
        "phase_spans": [
            [int(span.start), int(span.end), vocabulary.phases.index(span.phase)] for span in span_df.itertuples()
        ],
        "actions": actions,
    }
