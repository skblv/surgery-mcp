"""The tools the language model orchestrates.

Every tool takes validated arguments and returns a compact result for the model
plus, optionally, views for the viewer. The model works from these results and
never reads raw annotations.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from surgery_mcp.corpus.datasets import Dataset
from surgery_mcp.corpus.search import ActionPattern, ClipOrder, dominant_phase, search_clips, top_actions
from surgery_mcp.corpus.similarity import find_similar_clips
from surgery_mcp.corpus.statistics import GroupKey, Measure, aggregate, timeline, video_summary
from surgery_mcp.corpus.store import ACTION_GAP_SECONDS, COMPONENT_NAMES, Corpus
from surgery_mcp.tooling import Tool, ToolContext, ToolOutput, phase_clip
from surgery_mcp.typical import typicality_tool
from surgery_mcp.views import (
    MAX_COMPARED_CLIPS,
    ChartBlock,
    ChartPoint,
    ChartSeries,
    Clip,
    ClipsBlock,
    CompareBlock,
    PlayerBlock,
    View,
    clip_title,
    readable,
)

MAX_VIEW_CLIPS = 40
MAX_RESULT_CLIPS = 50
MAX_AGGREGATE_ROWS = 100

MEASURE_TITLES: dict[str, str] = {
    "seconds": "Seconds",
    "actions": "Actions",
    "videos": "Procedures",
    "mean_action_seconds": "Mean action length, s",
    "share_of_time": "Share of time",
}


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


class VideoSummaryArgs(BaseModel):
    """Arguments of ``video_summary``."""

    video_id: str = Field(description="Procedure id")


class TimelineArgs(BaseModel):
    """Arguments of ``timeline``."""

    video_id: str = Field(description="Procedure id")
    start: int | None = Field(default=None, description="First second of the range; defaults to 0")
    end: int | None = Field(default=None, description="End second of the range; defaults to the end of the procedure")


class SearchClipsArgs(BaseModel):
    """Arguments of ``search_clips``."""

    pattern: ActionPattern = Field(
        description="Action pattern that must be active. Leave a component out to match anything."
    )
    together_with: ActionPattern | None = Field(
        default=None,
        description="Second pattern that must be active in the same second, done by a different instrument",
    )
    then: ActionPattern | None = Field(
        default=None,
        description=(
            "Pattern that must begin after `pattern` begins and at most `within_seconds` after it ends. "
            "Returned clips span both."
        ),
    )
    within_seconds: int = Field(default=30, ge=0, description="Longest pause allowed before `then` begins")
    phase: str | None = Field(default=None, description="Only match inside this phase")
    video_ids: list[str] | None = Field(default=None, description="Only search these procedures")
    min_duration: int = Field(default=1, ge=1, description="Shortest clip to keep, in seconds")
    order: ClipOrder = Field(default="longest", description="Sort by duration, or by procedure and time")
    limit: int = Field(default=10, ge=1, le=MAX_RESULT_CLIPS, description="Clips to return to you")
    show: bool = Field(default=True, description="Open the clips as a tab in the viewer")


class SimilarClipsArgs(BaseModel):
    """Arguments of ``similar_clips``."""

    video_id: str = Field(description="Procedure id of the reference clip")
    start: int = Field(description="First second of the reference clip")
    end: int = Field(description="End second of the reference clip")
    limit: int = Field(default=5, ge=1, le=20, description="Number of similar clips")
    include_same_video: bool = Field(default=False, description="Also search the rest of the same procedure")
    video_ids: list[str] | None = Field(default=None, description="Only search these procedures")
    show: bool = Field(default=True, description="Open the reference and its matches as a tab in the viewer")


class AggregateArgs(BaseModel):
    """Arguments of ``aggregate``."""

    group_by: list[GroupKey] = Field(min_length=1, max_length=2, description="One or two grouping keys")
    measure: Measure = Field(
        default="seconds",
        description=(
            "seconds: time the activity is annotated; actions: number of continuous actions; "
            "videos: procedures in which it occurs; mean_action_seconds: average action length; "
            "share_of_time: seconds divided by elapsed time"
        ),
    )
    pattern: ActionPattern | None = Field(default=None, description="Only count activity matching this pattern")
    phase: str | None = Field(default=None, description="Only count this phase")
    video_ids: list[str] | None = Field(default=None, description="Only count these procedures")
    limit: int = Field(default=20, ge=1, le=MAX_AGGREGATE_ROWS, description="Groups to return")
    ascending: bool = Field(default=False, description="Smallest groups first")
    show: bool = Field(default=True, description="Open the result as a chart tab in the viewer")


class ClipArgs(BaseModel):
    """A clip named by the model."""

    video_id: str = Field(description="Procedure id")
    start: int = Field(description="First second")
    end: int = Field(description="End second")
    caption: str | None = Field(default=None, description="A few words shown with the clip")


class ShowVideoArgs(BaseModel):
    """Arguments of ``show_video``."""

    video_id: str = Field(description="Procedure id")
    start: int | None = Field(default=None, description="Second to start at; defaults to the beginning")
    end: int | None = Field(default=None, description="Second to stop at; defaults to the end")
    title: str | None = Field(default=None, description="Tab title, a few words")


class ShowClipsArgs(BaseModel):
    """Arguments of ``show_clips``."""

    title: str = Field(description="Tab title, a few words")
    clips: list[ClipArgs] = Field(min_length=1, max_length=MAX_VIEW_CLIPS)
    reference: ClipArgs | None = Field(default=None, description="Clip pinned beside the list for comparison")


class ShowComparisonArgs(BaseModel):
    """Arguments of ``show_comparison``."""

    clips: list[ClipArgs] = Field(min_length=2, max_length=MAX_COMPARED_CLIPS)
    title: str | None = Field(default=None, description="Tab title, a few words")


class PythonArgs(BaseModel):
    """Arguments of ``python``."""

    code: str = Field(description="Python source to run")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def pattern_title(pattern: ActionPattern) -> str:
    """Name a pattern by the components it fixes.

    Args:
        pattern: An action pattern.

    Returns:
        A title such as ``clipper · clip · cystic duct``.
    """
    parts = [readable(getattr(pattern, component)) for component in COMPONENT_NAMES if getattr(pattern, component)]
    return " · ".join(parts) if parts else "any activity"


def group_title(dataset: Dataset, group_by: list[str]) -> str:
    """Name the grouping of a statistic in the words of a dataset.

    Args:
        dataset: The dataset the statistic is about.
        group_by: Grouping keys.

    Returns:
        Text such as ``video and step``.
    """
    return " and ".join(dataset.phase_word if key == "phase" else key for key in group_by)


def checked_clip(corpus: Corpus, clip: ClipArgs) -> Clip:
    """Validate a clip named by the model.

    Args:
        corpus: The annotated procedures.
        clip: The clip as given.

    Returns:
        A clip for the viewer.

    Raises:
        UnknownNameError: If the procedure does not exist.
        ValueError: If the range is not inside the procedure.
    """
    start, end = corpus.require_clip(clip.video_id, clip.start, clip.end)
    return Clip(video_id=clip.video_id, start=start, end=end, caption=clip.caption)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def run_video_summary(args: VideoSummaryArgs, context: ToolContext) -> ToolOutput:
    """Summarise one procedure.

    Args:
        args: Tool arguments.
        context: Data the tool works on.

    Returns:
        The summary; no view.
    """
    return ToolOutput(video_summary(context.corpus, args.video_id))


def run_timeline(args: TimelineArgs, context: ToolContext) -> ToolOutput:
    """Describe what happens in a procedure or part of it.

    Args:
        args: Tool arguments.
        context: Data the tool works on.

    Returns:
        The timeline; no view.
    """
    return ToolOutput(timeline(context.corpus, args.video_id, args.start or 0, args.end))


def run_search_clips(args: SearchClipsArgs, context: ToolContext) -> ToolOutput:
    """Find clips matching an action pattern.

    Args:
        args: Tool arguments.
        context: Data the tool works on.

    Returns:
        Match counts and the first clips; a clip list view.
    """
    corpus = context.corpus
    clip_match_df = search_clips(
        corpus,
        args.pattern,
        together_with=args.together_with,
        then=args.then,
        within_seconds=args.within_seconds,
        phase=args.phase,
        video_ids=args.video_ids,
        min_duration=args.min_duration,
        order=args.order,
    )
    result = {
        "clips_found": len(clip_match_df),
        "videos_with_match": int(clip_match_df["video_id"].nunique()),
        "videos_searched": len(args.video_ids or corpus.video_ids),
        "total_seconds": int(clip_match_df["duration"].sum()),
        "clips": clip_match_df.head(args.limit).to_dict("records"),
    }
    if clip_match_df.empty:
        return ToolOutput(result)
    result["median_duration"] = int(clip_match_df["duration"].median())

    title = pattern_title(args.pattern)
    if args.together_with:
        title += f" + {pattern_title(args.together_with)}"
    if args.then:
        title += f" → {pattern_title(args.then)}"
    clips = [
        Clip(video_id=match.video_id, start=match.start, end=match.end, caption=readable(match.phase))
        for match in clip_match_df.head(MAX_VIEW_CLIPS).itertuples()
    ]
    views = [View(title=title, blocks=[ClipsBlock(clips=clips)])] if args.show else []
    return ToolOutput(result, views)


def run_similar_clips(args: SimilarClipsArgs, context: ToolContext) -> ToolOutput:
    """Find clips with a pattern of actions similar to a reference clip.

    Args:
        args: Tool arguments.
        context: Data the tool works on.

    Returns:
        The reference clip's content and its matches; a clip list view with the reference pinned.
    """
    corpus = context.corpus
    similar_clip_df = find_similar_clips(
        context.index,
        args.video_id,
        args.start,
        args.end,
        limit=args.limit,
        include_same_video=args.include_same_video,
        video_ids=args.video_ids,
    )
    reference_phase = dominant_phase(corpus, args.video_id, args.start, args.end)
    result = {
        "reference": {
            "video_id": args.video_id,
            "start": args.start,
            "end": args.end,
            "phase": reference_phase,
            "actions": top_actions(corpus, args.video_id, args.start, args.end, limit=5),
        },
        "similar": similar_clip_df.to_dict("records"),
    }
    if similar_clip_df.empty or not args.show:
        return ToolOutput(result)

    reference = Clip(video_id=args.video_id, start=args.start, end=args.end, caption=readable(reference_phase))
    clips = [
        Clip(
            video_id=match.video_id,
            start=match.start,
            end=match.end,
            caption=readable(match.phase),
            score=match.similarity,
        )
        for match in similar_clip_df.itertuples()
    ]
    title = f"Similar to {clip_title(args.video_id, args.start, args.end)}"
    return ToolOutput(result, [View(title=title, blocks=[ClipsBlock(reference=reference, clips=clips)])])


def run_aggregate(args: AggregateArgs, context: ToolContext) -> ToolOutput:
    """Aggregate annotated activity over one or two groupings.

    Args:
        args: Tool arguments.
        context: Data the tool works on.

    Returns:
        One row per group; a bar chart view.
    """
    corpus = context.corpus
    group_measure_df = aggregate(
        corpus,
        args.group_by,
        measure=args.measure,
        pattern=args.pattern,
        phase=args.phase,
        video_ids=args.video_ids,
        limit=args.limit,
        ascending=args.ascending,
    )
    result = {"rows": group_measure_df.to_dict("records")}
    if group_measure_df.empty or not args.show:
        return ToolOutput(result)

    group_columns = [column for column in group_measure_df.columns if column != args.measure]
    points = []
    for row in group_measure_df.to_dict("records"):
        label = " · ".join(row[column] if column == "video_id" else readable(row[column]) for column in group_columns)
        clip = phase_clip(corpus, row["video_id"], row.get("phase", args.phase)) if "video_id" in row else None
        points.append(ChartPoint(x=label, y=float(row[args.measure]), clip=clip))

    title_parts = [f"{MEASURE_TITLES[args.measure]} by {group_title(corpus.dataset, args.group_by)}"]
    if args.pattern:
        title_parts.append(pattern_title(args.pattern))
    if args.phase:
        title_parts.append(readable(args.phase))
    chart = ChartBlock(kind="bar", y_label=MEASURE_TITLES[args.measure], series=[ChartSeries(points=points)])
    return ToolOutput(result, [View(title=" · ".join(title_parts), blocks=[chart])])


def run_show_video(args: ShowVideoArgs, context: ToolContext) -> ToolOutput:
    """Open a procedure in the viewer, optionally bounded to a clip.

    Args:
        args: Tool arguments.
        context: Data the tool works on.

    Returns:
        A confirmation; a player view.
    """
    corpus = context.corpus
    duration = corpus.duration_by_video[corpus.require_video(args.video_id)]
    start, end = corpus.require_clip(args.video_id, args.start or 0, duration if args.end is None else args.end)
    is_whole = start == 0 and end == duration
    title = args.title or (args.video_id if is_whole else clip_title(args.video_id, start, end))
    view = View(title=title, blocks=[PlayerBlock(clip=Clip(video_id=args.video_id, start=start, end=end))])
    return ToolOutput({"opened": title}, [view])


def run_show_clips(args: ShowClipsArgs, context: ToolContext) -> ToolOutput:
    """Open a list of clips in the viewer.

    Args:
        args: Tool arguments.
        context: Data the tool works on.

    Returns:
        A confirmation; a clip list view.
    """
    corpus = context.corpus
    block = ClipsBlock(
        reference=checked_clip(corpus, args.reference) if args.reference else None,
        clips=[checked_clip(corpus, clip) for clip in args.clips],
    )
    return ToolOutput({"opened": args.title}, [View(title=args.title, blocks=[block])])


def run_show_comparison(args: ShowComparisonArgs, context: ToolContext) -> ToolOutput:
    """Open clips side by side in the viewer.

    Args:
        args: Tool arguments.
        context: Data the tool works on.

    Returns:
        A confirmation; a comparison view.
    """
    clips = [checked_clip(context.corpus, clip) for clip in args.clips]
    title = args.title or " vs ".join(clip.video_id for clip in clips)
    return ToolOutput({"opened": title}, [View(title=title, blocks=[CompareBlock(clips=clips)])])


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


PYTHON_TOOL_NAME = "python"


def generic_tool_descriptions(corpus: Corpus) -> dict[str, str]:
    """Build dataset-appropriate descriptions for the general surgical tools."""
    components = ", ".join(corpus.vocabulary.components)
    phase = corpus.dataset.phase_word
    return {
        "search_clips": (
            f"Find every clip matching an action pattern ({components}; any component may be omitted). "
            f"Continuous runs are bridged across gaps of up to {ACTION_GAP_SECONDS} seconds. "
            "Optionally require a second pattern at the same time (together_with) or a following one (then)."
        ),
        "similar_clips": (
            "Find clips in other procedures whose pattern of annotated actions is most similar to a reference clip. "
            "Similarity is 0 to 1 and reflects which actions are active, for how long, and in what order."
        ),
        "aggregate": (
            f"Compute statistics over the corpus grouped by one or two of video, phase (the {phase}), "
            f"{components}" + (", action" if len(corpus.vocabulary.components) > 1 else "") + ", "
            "measuring seconds, action counts, procedure counts, mean action length, or share of time."
        ),
        "video_summary": (
            f"Overview of one procedure: duration, {phase}s with time ranges, share of time with no action in view, "
            "and time per annotated component."
        ),
        "timeline": (
            f"Chronological breakdown of a procedure or time range: {phase}s and continuous actions. "
            f"Long ranges are summarised per {phase}; pass a shorter range for every individual action."
        ),
    }


PYTHON_INTRODUCTION = """\
Run Python for analysis the other tools cannot express. The code runs in a sandbox with no network or file access.
Every call starts from scratch: variables, imports, and functions from earlier calls are gone, so each call must be \
self-contained.
Print what you need: you see stdout and the value of the last expression, both truncated, so aggregate before printing.

scipy can be imported, for rank correlations, tests, and clustering. Available without importing: np, pd, and"""

PYTHON_DISPLAY = """\
Display (each opens a tab in the viewer)
- show_chart(title, x, y, kind="bar", x_label=None, y_label=None, clips=None, highlight=None, stacked=False): kind is \
bar, line, or scatter; y is a flat list of numbers, or a dict of name -> list for several series; stacked=True draws \
the series of a bar chart as parts of one bar per x, which suits parts of a whole such as phase time per procedure; \
highlight is one x value to mark, such as "@@VIDEO_ID@@"; clips is an optional list of (video_id, start, end) aligned \
with x that makes points clickable
- show_table(title, table): table is a DataFrame; rows with video_id, start, end columns become clickable clips
- show_clips(title, clips, reference=None): clips is a DataFrame with video_id, start, end or a list of \
(video_id, start, end)
- show_video(video_id, start=None, end=None, title=None)
- show_comparison(clips, title=None): two to four (video_id, start, end)"""


def python_description(corpus: Corpus) -> str:
    """Tell the model what its Python sandbox holds for a dataset.

    Args:
        corpus: The annotated procedures, whose tables the sandbox exposes.

    Returns:
        The description of the ``python`` tool.
    """
    dataset, vocabulary = corpus.dataset, corpus.vocabulary

    def columns(table_name: str) -> str:
        return ", ".join(getattr(corpus, table_name).columns)

    tables = [
        f"- action_span_df: one row per continuous action. {columns('action_span_df')}",
        f"- second_action_df: one row per active action per second. {columns('second_action_df')}",
        f"- second_phase_df: one row per second. {columns('second_phase_df')}",
    ]
    if dataset.outside_phase is None:
        tables.append(f"- phase_span_df: one row per stretch of a phase. {columns('phase_span_df')}")
    else:
        tables += [
            "- phase_span_df: one row per stretch of a phase, which lasts until another phase begins; "
            f"outside_seconds counts the seconds of {dataset.outside_phase} inside it. {columns('phase_span_df')}",
            f"- outside_span_df: one row per stretch of {dataset.outside_phase}, with the phases on either side. "
            f"{columns('outside_span_df')}",
        ]
    tables.append(
        "- video_summary_df: one row per procedure. video_id, duration, <phase>_seconds for every phase, actions"
    )

    pattern_arguments = "".join(f"{component}=None, " for component in vocabulary.components)
    first_component = vocabulary.components[0]
    example_pattern = f'{{"{first_component}": "{vocabulary.names(first_component)[0]}"}}'
    functions = [
        f"- search_clips({pattern_arguments}together_with=None, then=None, within_seconds=30, phase=None, "
        'video_ids=None, min_duration=1, order="longest") -> DataFrame; together_with and then are dicts such as '
        f"{example_pattern}",
        "- similar_clips(video_id, start, end, limit=5, include_same_video=False, video_ids=None) -> DataFrame",
        "- typicality(video_id, start=None, end=None, phase=None, definition=None) -> dict; its "
        '"definitions" entry is a list of dicts with "name", "typical_if", "rule", "verdict" and the counts behind '
        "the verdict. There is no overall verdict.",
        f'- aggregate(group_by, measure="seconds", {pattern_arguments}phase=None, video_ids=None, limit=20, '
        "ascending=False) -> DataFrame",
        "- video_summary(video_id) -> dict, timeline(video_id, start=0, end=None) -> dict",
    ]

    sections = [
        PYTHON_INTRODUCTION,
        "\n".join(["Tables (pandas DataFrames)", *tables]),
        "\n".join(["Functions (same behaviour as the tools, returning data instead of opening tabs)", *functions]),
        PYTHON_DISPLAY.replace("@@VIDEO_ID@@", corpus.video_ids[0]),
    ]
    return "\n\n".join(sections)


DISPLAY_TOOLS: tuple[Tool, ...] = (
    Tool(
        name="show_video",
        description="Open a procedure in the viewer, optionally starting and stopping at given seconds.",
        args_model=ShowVideoArgs,
        run=run_show_video,
    ),
    Tool(
        name="show_clips",
        description="Open a hand-picked list of clips in the viewer, optionally beside a reference clip.",
        args_model=ShowClipsArgs,
        run=run_show_clips,
    ),
    Tool(
        name="show_comparison",
        description="Open two to four clips side by side in the viewer.",
        args_model=ShowComparisonArgs,
        run=run_show_comparison,
    ),
)


def tools_for(corpus: Corpus) -> dict[str, Tool]:
    """Return the tools the model has for a corpus."""
    described = generic_tool_descriptions(corpus)
    components = corpus.vocabulary.components
    group_keys = ["video", "phase", *components, *(["action"] if len(components) > 1 else [])]
    tools = (
        Tool(
            name="search_clips",
            description=described["search_clips"],
            args_model=SearchClipsArgs,
            run=run_search_clips,
        ),
        Tool(
            name="similar_clips",
            description=described["similar_clips"],
            args_model=SimilarClipsArgs,
            run=run_similar_clips,
        ),
        typicality_tool(corpus),
        Tool(
            name="aggregate",
            description=described["aggregate"],
            args_model=AggregateArgs,
            run=run_aggregate,
            allowed_values={"group_by": group_keys},
        ),
        Tool(
            name="video_summary",
            description=described["video_summary"],
            args_model=VideoSummaryArgs,
            run=run_video_summary,
        ),
        Tool(name="timeline", description=described["timeline"], args_model=TimelineArgs, run=run_timeline),
        Tool(name=PYTHON_TOOL_NAME, description=python_description(corpus), args_model=PythonArgs, run=None),
        *DISPLAY_TOOLS,
    )
    return {tool.name: tool for tool in tools}


def restrict_enum(schema: dict, allowed: Sequence[str]) -> dict:
    """Narrow the values a string property, or the items of a list property, may take.

    Args:
        schema: Schema of a property that lists its values, or of a list of such values.
        allowed: The values to keep.

    Returns:
        The schema with only the allowed values, in their original order.
    """
    if "items" in schema:
        return {**schema, "items": restrict_enum(schema["items"], allowed)}
    return {**schema, "enum": [value for value in schema["enum"] if value in allowed]}


def simplify_schema(
    schema: dict,
    definitions: dict,
    enum_by_property: dict[str, list[str]],
    allowed_by_property: Mapping[str, Sequence[str]],
    dropped_properties: frozenset[str],
) -> dict:
    """Rewrite a pydantic JSON schema into the plain subset every provider accepts.

    References are inlined, optional fields lose their null alternative, titles
    and null defaults are dropped, and known name fields gain their allowed values.

    Args:
        schema: A schema node.
        definitions: The ``$defs`` of the root schema.
        enum_by_property: Allowed values for string properties that list none, by property name.
        allowed_by_property: The values to keep of properties that list their own, by property name.
        dropped_properties: Names of properties to leave out.

    Returns:
        The simplified node.
    """
    if "anyOf" in schema:
        alternatives = [option for option in schema["anyOf"] if option.get("type") != "null"]
        if len(alternatives) == 1:
            schema = {**{key: value for key, value in schema.items() if key != "anyOf"}, **alternatives[0]}
    if "$ref" in schema:
        referenced = definitions[schema["$ref"].rsplit("/", 1)[-1]]
        schema = {**referenced, **{key: value for key, value in schema.items() if key != "$ref"}}

    def simplify(node: dict) -> dict:
        return simplify_schema(node, definitions, enum_by_property, allowed_by_property, dropped_properties)

    simplified = {}
    for key, value in schema.items():
        if key in ("title", "$defs") or (key == "default" and value is None):
            continue
        if key == "properties":
            simplified[key] = {}
            for name, child in value.items():
                if name in dropped_properties:
                    continue
                child = simplify(child)
                if name in enum_by_property and child.get("type") == "string" and "enum" not in child:
                    child = {**child, "enum": enum_by_property[name]}
                if name in allowed_by_property:
                    child = restrict_enum(child, allowed_by_property[name])
                simplified[key][name] = child
        elif key == "items":
            simplified[key] = simplify(value)
        else:
            simplified[key] = value
    return simplified


def tool_definitions(corpus: Corpus) -> list[dict]:
    """Describe every tool of a dataset in the function-calling format of the chat completions API.

    Arguments are cut to what the dataset annotates: a component it lacks is
    not a field of an action pattern, and a tool lists only the values the
    dataset supports.

    Args:
        corpus: The annotated procedures, which supply the allowed names.

    Returns:
        One function definition per tool.
    """
    vocabulary = corpus.vocabulary
    components = vocabulary.components
    enum_by_property = {component: list(vocabulary.names(component)) for component in components}
    enum_by_property["phase"] = list(vocabulary.phases)
    dropped_properties = frozenset(COMPONENT_NAMES) - frozenset(components)
    definitions = []
    for tool in tools_for(corpus).values():
        schema = tool.args_model.model_json_schema()
        parameters = simplify_schema(
            schema, schema.get("$defs", {}), enum_by_property, tool.allowed_values, dropped_properties
        )
        parameters.pop("description", None)
        definitions.append(
            {
                "type": "function",
                "function": {"name": tool.name, "description": tool.description, "parameters": parameters},
            }
        )
    return definitions


def to_plain(value: object) -> object:
    """Convert numpy and pandas scalars and containers into plain JSON-ready values.

    Args:
        value: Anything a tool may put in its result.

    Returns:
        The same data built from dicts, lists, strings, numbers, booleans, and ``None``.
    """
    if isinstance(value, dict):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple | np.ndarray | pd.Series):
        return [to_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_tool(name: str, arguments: dict, context: ToolContext) -> ToolOutput:
    """Validate arguments and run a tool."""
    tool = tools_for(context.corpus)[name]
    if tool.run is None:
        raise KeyError(f"{name} is not executed by run_tool")
    output = tool.run(tool.args_model.model_validate(arguments), context)
    return ToolOutput(result=to_plain(output.result), views=output.views)
