"""The typicality tool: whether a clip, a phase, or a procedure was done the way the others do it."""

from pydantic import BaseModel, Field, model_validator

from surgery_mcp.corpus.store import Corpus
from surgery_mcp.corpus.typicality import (
    VERDICTS,
    DefinitionName,
    clip_typicality,
    definitions_by_scope,
    keep_definition,
    phase_shares,
    phase_typicality,
    video_typicality,
)
from surgery_mcp.tooling import Tool, ToolContext, ToolOutput, out_of, percent, phase_clip
from surgery_mcp.views import (
    ChartBlock,
    ChartPoint,
    ChartSeries,
    Clip,
    ClipsBlock,
    PlayerBlock,
    Prompt,
    TableBlock,
    View,
    action_label,
    clip_title,
    format_time,
    readable,
)

# Clips shown beside a judged clip: its close matches and what the others do in its place.
MAX_TYPICALITY_CLIPS = 6

# How the tool's description glosses the definitions a procedure is judged by; ``{phase}`` stands for
# what the dataset calls a unit of its workflow.
PROCEDURE_DEFINITION_GLOSSES: dict[str, str] = {
    "duration": "duration",
    "order": "order (of {phase}s)",
    "phases": "phases (division of time among {phase}s)",
    "mix": "mix",
}

TYPICALITY_DESCRIPTION = (
    "Judge whether part of a procedure was done the way the other procedures do it. Give start and end to "
    "judge a clip, phase to judge a whole {phase}, or neither to judge the whole procedure. Typical has "
    "several meanings, so the result applies several definitions and returns each with what it means "
    "(typical_if), its rule, a verdict, and the number of other procedures behind the verdict. "
    "A clip is judged by actions (do others perform its main actions in this {phase}), amount (do they keep "
    "at them as long), and pattern (does a closely matching stretch exist elsewhere). A {phase} is judged by "
    "actions, mix (division of its time among actions), and duration. A procedure is judged by "
    "{procedure_definitions}. The result also lists the actions involved with counts of other procedures, "
    "what the others do in their place with example clips, and close matches elsewhere."
)


class TypicalityArgs(BaseModel):
    """Arguments of ``typicality``."""

    video_id: str = Field(description="Procedure id")
    start: int | None = Field(default=None, description="First second of a clip to judge")
    end: int | None = Field(default=None, description="End second of a clip to judge")
    phase: str | None = Field(default=None, description="Judge this whole phase instead of a clip")
    definition: DefinitionName | None = Field(
        default=None,
        description=(
            "Judge by this one definition of typical only; set it when the user has chosen one. "
            "Leave out to apply every definition that fits what is judged."
        ),
    )
    show: bool = Field(default=True, description="Open the evidence as a tab in the viewer")

    @model_validator(mode="after")
    def check_mode(self) -> "TypicalityArgs":
        """Require exactly one way of choosing what to judge.

        Returns:
            The validated arguments.

        Raises:
            ValueError: If a clip is half specified or combined with a phase.
        """
        if (self.start is None) != (self.end is None):
            raise ValueError("give both start and end, or neither")
        if self.start is not None and self.phase is not None:
            raise ValueError("give either a clip (start and end) or a phase, not both")
        return self


# Fields of a judged definition that count the other procedures in which the same thing is found.
AGREEMENT_FIELDS = (
    "others_with_same_order",
    "others_with_close_match",
    "others_with_as_much",
    "others_with_it_in_this_phase",
)


def evidence_in_brief(definition: dict) -> str:
    """Sum up in a few words what a verdict rests on.

    Args:
        definition: One judged definition of a typicality report.

    Returns:
        Text such as ``3 of 49``, ``7 of 49 less alike``, or ``44 shorter · 5 longer``.
    """
    compared = definition["others_compared"]
    if "others_less_like_the_rest" in definition:
        return f"{out_of(definition['others_less_like_the_rest'], compared)} less alike"
    if "others_shorter" in definition:
        return f"{definition['others_shorter']} shorter · {definition['others_longer']} longer"
    counted = next(field for field in AGREEMENT_FIELDS if field in definition)
    return out_of(definition[counted], compared)


def definitions_table(report: dict, subject: str, clip: Clip | None = None) -> TableBlock:
    """Lay out the definitions of typical a report applied.

    Every definition is a question the user can put to the assistant with one click.

    Args:
        report: A typicality report.
        subject: What was judged, as the user would name it.
        clip: Clip to attach to the question.

    Returns:
        A table with one row per definition: what typical means, the counts, and the verdict.
    """
    rows = [
        [
            Prompt(
                label=definition["typical_if"][0].upper() + definition["typical_if"][1:],
                prompt=f"Is {subject} typical in the sense that {definition['typical_if']}?",
                clip=clip,
                hint=definition["rule"],
            ),
            evidence_in_brief(definition),
            definition["verdict"],
        ]
        for definition in report["definitions"]
    ]
    return TableBlock(columns=["Typical if", "Other procedures", "Verdict"], rows=rows)


def shared_actions_table(actions: list[dict], absent: list[dict], here: str, compared: int) -> TableBlock:
    """Lay out how a phase or procedure divides its time among actions, next to the others.

    Args:
        actions: Records from ``notable_actions``.
        absent: Records from ``absent_actions``.
        here: Column title for the judged material.
        compared: Number of other procedures compared with.

    Returns:
        A table with one row per action.
    """
    rows = [
        [
            action_label(action["action"]),
            percent(action.get("share_here", 0)),
            percent(action["median_share_in_others"]),
            out_of(action["others_with_it"], compared),
        ]
        for action in [*actions, *absent]
    ]
    return TableBlock(columns=["Action", here, "Others' median", "Others doing it"], rows=rows)


def clip_typicality_output(args: TypicalityArgs, context: ToolContext) -> ToolOutput:
    """Judge a clip and show it beside what the other procedures do.

    Args:
        args: Tool arguments with ``start`` and ``end`` set.
        context: Data the tool works on.

    Returns:
        The report; a view with the clip beside its close matches and clips of
        what the others do in its place, the definitions applied, and how many
        other procedures share each of its actions.
    """
    phase_word = context.corpus.dataset.phase_word
    report = keep_definition(clip_typicality(context.index, args.video_id, args.start, args.end), args.definition)
    if not args.show:
        return ToolOutput(report)

    applied = {definition["name"] for definition in report["definitions"]}
    clip = Clip(video_id=args.video_id, start=args.start, end=args.end)
    reference = clip.model_copy(update={"caption": readable(report["phase"])})
    others = []
    if "pattern" in applied:
        others += [
            Clip(video_id=match["video_id"], start=match["start"], end=match["end"], score=match["similarity"])
            for match in report["close_matches"]
        ]
    if applied & {"actions", "amount"}:
        others += [
            Clip(**example, caption=action_label(related["action"]))
            for action in report["actions_in_clip"]
            if action["main"]
            for related in action.get("others_more_often_do", [])
            for example in related["examples"]
        ]
    blocks = [
        ClipsBlock(reference=reference, clips=others[:MAX_TYPICALITY_CLIPS]) if others else PlayerBlock(clip=clip),
        definitions_table(report, "this clip", clip),
    ]
    if applied & {"actions", "amount"}:
        in_clip = {action["action"] for action in report["actions_in_clip"]}
        rows = [
            [
                action_label(action["action"]),
                format_time(action["seconds"]),
                out_of(action["others_with_it_in_this_phase"], action["others_with_this_phase"]),
                out_of(action["others_with_as_much"], action["others_with_this_phase"]),
            ]
            for action in report["actions_in_clip"]
        ]
        rows += [
            [
                action_label(usual["action"]),
                format_time(usual["seconds_in_clip"]) if usual["seconds_in_clip"] else "–",
                out_of(usual["others_with_it_in_this_phase"], report["others_with_this_phase"]),
                None,
            ]
            for usual in report["others_mostly_do_in_this_phase"]
            if usual["action"] not in in_clip
        ]
        columns = ["Action", "In this clip", f"Others doing it in this {phase_word}", "Others keeping at it as long"]
        blocks.append(TableBlock(columns=columns, rows=rows))
    title = f"{clip_title(args.video_id, args.start, args.end)} vs others"
    return ToolOutput(report, [View(title=title, blocks=blocks)])


def phase_typicality_output(args: TypicalityArgs, context: ToolContext) -> ToolOutput:
    """Judge a phase and show it against the same phase elsewhere.

    Args:
        args: Tool arguments with ``phase`` set.
        context: Data the tool works on.

    Returns:
        The report; a view with the longest stretch of the phase, the
        definitions applied, its duration among all procedures, and its
        division of time among actions.
    """
    corpus = context.corpus
    report = keep_definition(phase_typicality(context.index, args.video_id, args.phase), args.definition)
    if not args.show:
        return ToolOutput(report)

    applied = {definition["name"] for definition in report["definitions"]}
    blocks = [
        PlayerBlock(clip=phase_clip(corpus, args.video_id, args.phase)),
        definitions_table(report, f"the {readable(args.phase)} of {args.video_id}"),
    ]
    if "duration" in applied:
        seconds_by_video, _ = phase_shares(corpus, corpus.vocabulary.phase_id(args.phase))
        points = [
            ChartPoint(x=video_id, y=seconds, clip=phase_clip(corpus, video_id, args.phase))
            for video_id, seconds in sorted(seconds_by_video.items(), key=lambda item: item[1])
        ]
        blocks.append(
            ChartBlock(kind="bar", y_label="Seconds", series=[ChartSeries(points=points)], highlight=args.video_id)
        )
    if applied & {"actions", "mix"}:
        blocks.append(
            shared_actions_table(
                report["actions_in_phase"],
                report["common_actions_absent_here"],
                f"Share of {corpus.dataset.phase_word}",
                report["others_with_this_phase"],
            )
        )
    title = f"{args.video_id} {readable(args.phase)} vs others"
    return ToolOutput(report, [View(title=title, blocks=blocks)])


def video_typicality_output(args: TypicalityArgs, context: ToolContext) -> ToolOutput:
    """Judge a whole procedure phase by phase.

    Args:
        args: Tool arguments with neither a clip nor a phase.
        context: Data the tool works on.

    Returns:
        The report; a view with the definitions applied, a row per phase that
        opens that phase, and the procedure's division of time among actions.
        A phase no other procedure has is listed with its duration alone.
    """
    corpus = context.corpus
    report = keep_definition(video_typicality(context.index, args.video_id), args.definition)
    if not args.show:
        return ToolOutput(report)

    applied = {definition["name"] for definition in report["definitions"]}
    rows = []
    for phase_row in report["phases"]:
        opened = phase_clip(corpus, args.video_id, phase_row["phase"])
        is_compared = phase_row["others_with_this_phase"] > 0
        rows.append(
            [
                opened.model_copy(update={"caption": readable(phase_row["phase"])}),
                format_time(phase_row["seconds"]),
                format_time(phase_row["median_seconds_in_others"]) if is_compared else "–",
                *(phase_row[name] if is_compared else None for name in ("duration", "actions", "mix")),
            ]
        )
    phase_title = corpus.dataset.phase_word.capitalize()
    columns = [phase_title, "Duration", "Others' median", "By duration", "By actions", "By division of time"]
    blocks = [definitions_table(report, args.video_id), TableBlock(columns=columns, rows=rows)]
    if "mix" in applied:
        blocks.append(shared_actions_table(report["actions_in_procedure"], [], "Share of operation", report["others"]))
    return ToolOutput(report, [View(title=f"{args.video_id} vs others", blocks=blocks)])


def run_typicality(args: TypicalityArgs, context: ToolContext) -> ToolOutput:
    """Judge how typical a clip, a phase, or a whole procedure is.

    Args:
        args: Tool arguments.
        context: Data the tool works on.

    Returns:
        The report and a view with the evidence.
    """
    if args.start is not None:
        return clip_typicality_output(args, context)
    if args.phase is not None:
        return phase_typicality_output(args, context)
    return video_typicality_output(args, context)


def name_call(arguments: dict) -> str:
    """Name a call of the typicality tool in a few words for the interface.

    Args:
        arguments: Parsed arguments as the model gave them; they may be incomplete.

    Returns:
        A label such as ``Typical? · VID35 14:57–15:38``.
    """
    video_id = str(arguments.get("video_id", ""))
    start, end = arguments.get("start"), arguments.get("end")
    if isinstance(start, int) and isinstance(end, int):
        return f"Typical? · {clip_title(video_id, start, end)}"
    if arguments.get("phase"):
        return f"Typical? · {video_id} {readable(str(arguments['phase']))}"
    return f"Typical? · {video_id}"


def sum_up(result: dict) -> str:
    """Sum up a typicality report in a few words for the interface.

    Args:
        result: The report given to the model.

    Returns:
        The verdict when one definition was applied, otherwise how many of them call it typical.
    """
    verdicts = [definition["verdict"] for definition in result["definitions"]]
    if len(verdicts) == 1:
        return verdicts[0]
    typical = sum(verdict == VERDICTS[0] for verdict in verdicts)
    return f"typical by {typical} of {len(verdicts)} definitions"


def typicality_tool(corpus: Corpus) -> Tool:
    """Describe the typicality tool in the words of a dataset.

    Args:
        corpus: The annotated procedures the tool judges.

    Returns:
        The tool. Its description names the definitions that apply to the
        dataset, and it only offers those and the phases of the operation itself.
    """
    dataset = corpus.dataset
    applicable = definitions_by_scope(dataset)
    glosses = [PROCEDURE_DEFINITION_GLOSSES[definition.name] for definition in applicable["procedure"]]
    description = TYPICALITY_DESCRIPTION.replace(
        "{procedure_definitions}", f"{', '.join(glosses[:-1])}, and {glosses[-1]}"
    )
    definition_names = dict.fromkeys(
        definition.name for definitions in applicable.values() for definition in definitions
    )
    return Tool(
        name="typicality",
        description=description.format(phase=dataset.phase_word),
        args_model=TypicalityArgs,
        run=run_typicality,
        label=name_call,
        summary=sum_up,
        allowed_values={"phase": corpus.operative_phases, "definition": list(definition_names)},
    )
