"""What the viewer can display.

A view is one tab in the viewer: a title and a stack of blocks. Tools build
views; the interface only has to know how to draw each kind of block.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from surgery_mcp.corpus.store import IDLE_VERB

MAX_COMPARED_CLIPS = 4


class Clip(BaseModel):
    """A stretch of one procedure, ``[start, end)`` in seconds.

    Attributes:
        video_id: Procedure id.
        start: First second.
        end: Second after the last second.
        caption: One short line describing the clip.
        score: Similarity to a reference clip, 0 to 1.
    """

    video_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    caption: str | None = None
    score: float | None = None

    @model_validator(mode="after")
    def check_range(self) -> "Clip":
        """Reject empty or reversed ranges.

        Returns:
            The validated clip.

        Raises:
            ValueError: If ``end`` is not after ``start``.
        """
        if self.end <= self.start:
            raise ValueError(f"clip end {self.end} must be after start {self.start}")
        return self


class PlayerBlock(BaseModel):
    """A video player that starts and stops at the bounds of one clip."""

    type: Literal["player"] = "player"
    clip: Clip


class ClipsBlock(BaseModel):
    """A list of clips with a player, optionally next to a pinned reference clip."""

    type: Literal["clips"] = "clips"
    reference: Clip | None = None
    clips: list[Clip]


class CompareBlock(BaseModel):
    """Two to four clips played side by side."""

    type: Literal["compare"] = "compare"
    clips: list[Clip] = Field(min_length=2, max_length=MAX_COMPARED_CLIPS)


class ChartPoint(BaseModel):
    """One value in a chart; ``clip`` makes the point open that clip when clicked."""

    x: str | float
    y: float
    clip: Clip | None = None


class ChartSeries(BaseModel):
    """A named sequence of chart points."""

    name: str | None = None
    points: list[ChartPoint]


class ChartBlock(BaseModel):
    """A bar, line, or scatter chart.

    Attributes:
        kind: How the points are drawn.
        x_label: Name of the x axis.
        y_label: Name of the y axis.
        series: One or more named sequences of points.
        highlight: An x value to mark.
        stacked: Draw the series of a bar chart as parts of one bar per x value.
    """

    type: Literal["chart"] = "chart"
    kind: Literal["bar", "line", "scatter"] = "bar"
    x_label: str | None = None
    y_label: str | None = None
    series: list[ChartSeries]
    highlight: str | None = None
    stacked: bool = False


class Prompt(BaseModel):
    """A question the user can put to the assistant by clicking it.

    Attributes:
        label: Text shown in the viewer.
        prompt: Message placed in the composer, for the user to send or edit.
        clip: Clip attached to that message.
        hint: Longer text shown when the pointer rests on the label.
    """

    label: str
    prompt: str
    clip: Clip | None = None
    hint: str | None = None


class TableBlock(BaseModel):
    """A table; a cell holding a clip opens it when clicked, and one holding a prompt drafts a message."""

    type: Literal["table"] = "table"
    columns: list[str]
    rows: list[list[str | float | Clip | Prompt | None]]


Block = Annotated[
    PlayerBlock | ClipsBlock | CompareBlock | ChartBlock | TableBlock,
    Field(discriminator="type"),
]


class View(BaseModel):
    """One tab in the viewer."""

    title: str
    blocks: list[Block] = Field(min_length=1)


def block_clips(block: Block) -> list[Clip]:
    """List every clip a block can play.

    Args:
        block: A block of a view.

    Returns:
        The block's clips, including a pinned reference, chart points that
        open a clip, and table cells that hold one or attach one to a prompt.
    """
    if isinstance(block, PlayerBlock):
        return [block.clip]
    if isinstance(block, ClipsBlock):
        return [*block.clips, *([block.reference] if block.reference else [])]
    if isinstance(block, CompareBlock):
        return list(block.clips)
    if isinstance(block, ChartBlock):
        return [point.clip for series in block.series for point in series.points if point.clip is not None]
    cells = [cell for row in block.rows for cell in row]
    prompted = [cell.clip for cell in cells if isinstance(cell, Prompt) and cell.clip is not None]
    return [*(cell for cell in cells if isinstance(cell, Clip)), *prompted]


def format_time(seconds: int) -> str:
    """Format a number of seconds as ``m:ss`` or ``h:mm:ss``.

    Args:
        seconds: Whole seconds.

    Returns:
        The formatted time.
    """
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def readable(name: str) -> str:
    """Turn an annotation name such as ``cystic_duct`` into ``cystic duct``.

    Args:
        name: A vocabulary name.

    Returns:
        The name with separators replaced by spaces.
    """
    return name.replace("_", " ").replace(",", " · ")


def action_label(action: str) -> str:
    """Name an action for the viewer.

    Args:
        action: An action name such as ``grasper,retract,gallbladder`` or ``suction``.

    Returns:
        ``grasper · retract · gallbladder`` or ``suction``; ``grasper idle``
        for an instrument that is in view without acting on anything.
    """
    instrument, *others = action.split(",")
    return f"{readable(instrument)} idle" if IDLE_VERB in others else readable(action)


def clip_title(video_id: str, start: int, end: int) -> str:
    """Build a tab title for a clip such as ``VID01 12:10–12:40``.

    Args:
        video_id: Procedure id.
        start: First second.
        end: Second after the last second.

    Returns:
        The title.
    """
    return f"{video_id} {format_time(start)}–{format_time(end)}"
