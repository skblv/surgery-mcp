"""Find clips with a similar pattern of surgical actions.

A clip is described by how much of its time each action is active. Rare
actions weigh more than ubiquitous ones, the coarser activity of each
component of an action (instrument, verb, target) lets partial matches count,
and the same description of each half of the clip makes the order of events
matter. Two clips are compared by the cosine of their descriptions, so
similarity runs from 0 (nothing shared) to 1.
"""

from functools import cached_property

import numpy as np
import pandas as pd

from surgery_mcp.corpus.search import dominant_phase, top_actions
from surgery_mcp.corpus.store import Corpus

ACTION_WEIGHT = 1.0
COMPONENT_WEIGHT = 0.5
HALF_WEIGHT = 0.5

SIMILAR_CLIP_COLUMNS = ["video_id", "start", "end", "duration", "similarity", "phase", "actions"]


class NoActivityError(ValueError):
    """Raised when a clip has no annotated instrument activity to compare."""


def normalise_rows(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to unit length, leaving all-zero rows untouched.

    Args:
        vectors: Array of shape ``(rows, features)``.

    Returns:
        Array of the same shape with unit-length rows.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


class SimilarityIndex:
    """Precomputed sums that describe any window of any procedure in constant time.

    Attributes:
        corpus: The annotated procedures.
    """

    def __init__(self, corpus: Corpus):
        """Build the index.

        Args:
            corpus: The annotated procedures.
        """
        self.corpus = corpus

    @cached_property
    def activity_by_video(self) -> dict[str, np.ndarray]:
        """Per-second activity of every action, followed by that of every name of each of its components."""
        vocabulary = self.corpus.vocabulary
        memberships = [
            np.eye(len(vocabulary.names(component)), dtype=np.int32)[vocabulary.action_component_ids(component)]
            for component in vocabulary.components
        ]
        activity_by_video = {}
        for video_id, presence in self.corpus.presence_by_video.items():
            action_activity = presence.astype(np.int32)
            component_activity = [(action_activity @ membership > 0).astype(np.int32) for membership in memberships]
            activity_by_video[video_id] = np.concatenate([action_activity, *component_activity], axis=1)
        return activity_by_video

    @cached_property
    def prefix_by_video(self) -> dict[str, np.ndarray]:
        """Running totals of activity, with a leading zero row, per procedure."""
        return {
            video_id: np.concatenate(
                [np.zeros((1, activity.shape[1]), dtype=np.int32), np.cumsum(activity, axis=0, dtype=np.int32)]
            )
            for video_id, activity in self.activity_by_video.items()
        }

    @cached_property
    def feature_weights(self) -> np.ndarray:
        """Weight of every feature: rarity (smoothed inverse frequency) times its block weight."""
        active_seconds = sum(activity.sum(axis=0) for activity in self.activity_by_video.values())
        rarity = np.log((self.corpus.total_seconds + 1) / (active_seconds + 1)) + 1
        action_count = len(self.corpus.vocabulary.action_components)
        block_weights = np.full(len(rarity), COMPONENT_WEIGHT)
        block_weights[:action_count] = ACTION_WEIGHT
        return (rarity * block_weights).astype(np.float32)

    def window_starts(self, video_id: str, length: int, stride: int = 1) -> np.ndarray:
        """List the start seconds of every window of a given length.

        Args:
            video_id: Procedure id.
            length: Window length in seconds.
            stride: Spacing between consecutive window starts.

        Returns:
            Integer array of start seconds; empty if the procedure is shorter than the window.
        """
        last_start = self.corpus.duration_by_video[video_id] - length
        return np.arange(0, last_start + 1, stride)

    def describe_windows(self, video_id: str, starts: np.ndarray, length: int) -> np.ndarray:
        """Describe windows of one procedure.

        Args:
            video_id: Procedure id.
            starts: Start second of every window.
            length: Window length in seconds.

        Returns:
            Unit-length description of every window, shape ``(windows, 3 * features)``.
        """
        prefix = self.prefix_by_video[video_id]
        first_half_length = length // 2
        second_half_length = length - first_half_length
        middles = starts + first_half_length
        ends = starts + length

        whole = (prefix[ends] - prefix[starts]) / length
        second_half = (prefix[ends] - prefix[middles]) / second_half_length
        if first_half_length:
            first_half = (prefix[middles] - prefix[starts]) / first_half_length
        else:
            first_half = np.zeros_like(whole)

        weights = self.feature_weights
        description = np.concatenate(
            [whole * weights, first_half * (weights * HALF_WEIGHT), second_half * (weights * HALF_WEIGHT)],
            axis=1,
        ).astype(np.float32)
        return normalise_rows(description)

    def describe_clip(self, video_id: str, start: int, end: int) -> np.ndarray:
        """Describe a single clip.

        Args:
            video_id: Procedure id.
            start: First second of the clip.
            end: Second after the last second of the clip.

        Returns:
            Unit-length description vector.

        Raises:
            NoActivityError: If no instrument is annotated anywhere in the clip.
        """
        description = self.describe_windows(video_id, np.array([start]), end - start)[0]
        if not description.any():
            raise NoActivityError(
                f"{video_id} {start}-{end} has no annotated instrument activity, so it cannot be compared"
            )
        return description


def best_windows(scores: np.ndarray, starts: np.ndarray, length: int, limit: int) -> list[tuple[int, float]]:
    """Pick the highest scoring windows that do not overlap each other.

    Args:
        scores: Score of every window; modified in place.
        starts: Start second of every window.
        length: Window length in seconds.
        limit: Maximum number of windows to return.

    Returns:
        ``(start, score)`` pairs, best first.
    """
    picked = []
    while len(picked) < limit and len(scores):
        best = int(np.argmax(scores))
        if not np.isfinite(scores[best]) or scores[best] <= 0:
            break
        picked.append((int(starts[best]), float(scores[best])))
        scores[np.abs(starts - starts[best]) < length] = -np.inf
    return picked


def find_similar_clips(
    index: SimilarityIndex,
    video_id: str,
    start: int,
    end: int,
    limit: int = 5,
    max_per_video: int = 1,
    include_same_video: bool = False,
    video_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Find the clips whose pattern of actions is closest to a reference clip.

    Args:
        index: The similarity index.
        video_id: Procedure id of the reference clip.
        start: First second of the reference clip.
        end: Second after the last second of the reference clip.
        limit: Number of clips to return.
        max_per_video: Most clips to return from any single procedure.
        include_same_video: Whether to also search the reference procedure,
            outside the reference clip.
        video_ids: Restrict the search to these procedures.

    Returns:
        A table with one row per similar clip: ``video_id``, ``start``, ``end``,
        ``duration``, ``similarity``, ``phase``, and ``actions`` (most active
        actions with their share of the clip), most similar first.

    Raises:
        UnknownNameError: If a procedure does not exist.
        ValueError: If the reference range is not inside its procedure.
        NoActivityError: If the reference clip has no instrument activity.
    """
    corpus = index.corpus
    start, end = corpus.require_clip(video_id, start, end)
    length = end - start
    reference = index.describe_clip(video_id, start, end)

    searched_ids = [corpus.require_video(candidate_id) for candidate_id in video_ids] if video_ids else corpus.video_ids
    match_records = []
    for candidate_id in searched_ids:
        if candidate_id == video_id and not include_same_video:
            continue
        starts = index.window_starts(candidate_id, length)
        if not len(starts):
            continue
        scores = index.describe_windows(candidate_id, starts, length) @ reference
        if candidate_id == video_id:
            scores[np.abs(starts - start) < length] = -np.inf
        for match_start, score in best_windows(scores, starts, length, max_per_video):
            match_records.append(
                {
                    "video_id": candidate_id,
                    "start": match_start,
                    "end": match_start + length,
                    "duration": length,
                    "similarity": round(score, 3),
                    "phase": dominant_phase(corpus, candidate_id, match_start, match_start + length),
                    "actions": top_actions(corpus, candidate_id, match_start, match_start + length),
                }
            )

    similar_clip_df = pd.DataFrame.from_records(match_records, columns=SIMILAR_CLIP_COLUMNS)
    return similar_clip_df.sort_values("similarity", ascending=False, kind="stable", ignore_index=True).head(limit)
