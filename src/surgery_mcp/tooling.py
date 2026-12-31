"""What every tool is made of: the data it works on, what it hands back, and how the model is told about it."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

from pydantic import BaseModel

from surgery_mcp.corpus.similarity import SimilarityIndex
from surgery_mcp.corpus.store import Corpus
from surgery_mcp.corpus.typicality import video_typicality
from surgery_mcp.views import Clip, View


@dataclass
class ToolOutput:
    """What a tool hands back.

    Attributes:
        result: Compact data for the model.
        views: Tabs to open in the viewer.
    """

    result: dict
    views: list[View] = field(default_factory=list)


@dataclass(frozen=True)
class ToolContext:
    """Data every tool works on.

    Attributes:
        corpus: The annotated procedures.
        index: The similarity index over them.
    """

    corpus: Corpus
    index: SimilarityIndex

    @cached_property
    def typicality_by_video(self) -> dict[str, dict]:
        """The whole-procedure typicality report of every procedure, computed on first use."""
        return {video_id: video_typicality(self.index, video_id) for video_id in self.corpus.video_ids}


@dataclass(frozen=True)
class Tool:
    """A tool the model can call.

    Attributes:
        name: Function name given to the model.
        description: When and how to use it.
        args_model: Model that validates the arguments.
        run: Implementation; ``None`` for tools executed elsewhere.
        label: Names a call in a few words for the interface, given the arguments as the model wrote them.
        summary: Sums up a result in a few words for the interface.
        allowed_values: The values the model may choose from, by argument name, for arguments of
            which a dataset supports fewer values than the arguments model accepts.
    """

    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[BaseModel, ToolContext], ToolOutput] | None
    label: Callable[[dict], str] | None = None
    summary: Callable[[dict], str | None] | None = None
    allowed_values: Mapping[str, Sequence[str]] = field(default_factory=dict)


def percent(share: float) -> str:
    """Format a share between 0 and 1 as a whole percentage.

    Args:
        share: Value between 0 and 1.

    Returns:
        Text such as ``42%``.
    """
    return f"{round(share * 100)}%"


def out_of(count: int | None, total: int) -> str:
    """Format a count of other procedures.

    Args:
        count: Number of other procedures, or ``None`` when there was nothing to count.
        total: Number of other procedures compared with.

    Returns:
        Text such as ``3 of 49``.
    """
    return "–" if count is None else f"{count} of {total}"


def whole_procedure(corpus: Corpus, video_id: str, caption: str | None = None) -> Clip:
    """Point at a procedure from its first second to its last.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.
        caption: A few words shown with the clip.

    Returns:
        The clip.
    """
    return Clip(video_id=video_id, start=0, end=corpus.duration_by_video[video_id], caption=caption)


def phase_clip(corpus: Corpus, video_id: str, phase: str | None) -> Clip:
    """Point at a procedure, or at its longest stretch of a phase.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.
        phase: Phase to point at, or ``None`` for the whole procedure.

    Returns:
        The clip to open; the whole procedure when it has no stretch of the phase.
    """
    if phase is not None:
        span_df = corpus.phase_span_df
        span_df = span_df[(span_df["video_id"] == video_id) & (span_df["phase"] == phase)]
        if len(span_df):
            longest_span = span_df.loc[span_df["duration"].idxmax()]
            return Clip(video_id=video_id, start=int(longest_span["start"]), end=int(longest_span["end"]))
    return whole_procedure(corpus, video_id)


def clock(seconds: float) -> str:
    """Format a length of time for a table column.

    Minutes are not folded into hours, so that a column of these sorts by length.

    Args:
        seconds: Seconds.

    Returns:
        Text such as ``12:05`` or ``65:46``.
    """
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02d}"
