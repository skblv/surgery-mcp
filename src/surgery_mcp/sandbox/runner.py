"""Run model-written Python against the corpus inside a throwaway process.

The process is started fresh for every run, so nothing the code does can leak
into the next run. It reads the code from stdin and writes a JSON report with
captured output, the value of the last expression, any views the code opened,
and the error if it failed.
"""

import argparse
import ast
import contextlib
import io
import json
import linecache
import resource
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from surgery_mcp.corpus.search import ActionPattern, search_clips
from surgery_mcp.corpus.similarity import SimilarityIndex, find_similar_clips
from surgery_mcp.corpus.statistics import aggregate, timeline, video_summary
from surgery_mcp.corpus.store import load_corpus
from surgery_mcp.corpus.typicality import clip_typicality, keep_definition, phase_typicality, video_typicality
from surgery_mcp.toolkit import MAX_VIEW_CLIPS, ToolContext, run_tool, to_plain
from surgery_mcp.views import ChartBlock, ChartPoint, ChartSeries, Clip, ClipsBlock, TableBlock, View

SOURCE_NAME = "<analysis>"
CPU_SECONDS = 20
MEMORY_BYTES = 2 * 1024**3
FILE_BYTES = 8 * 1024**2
OPEN_FILES = 128
PROCESSES = 32
MAX_OUTPUT_CHARACTERS = 6000
OUTPUT_TAIL_CHARACTERS = 1200
MAX_VALUE_CHARACTERS = 3000
MAX_VIEWS = 6
MAX_TABLE_ROWS = 200
MAX_CHART_POINTS = 400
CLIP_COLUMNS = ("video_id", "start", "end")
# Added to an unknown-name error, which mostly comes from relying on an earlier call.
FRESH_START_NOTE = "Nothing carries over from earlier calls: define every name this call uses in this call."


def shorten(text: str, limit: int) -> str:
    """Keep the beginning and the end of long text.

    Args:
        text: Text to shorten.
        limit: Maximum number of characters to keep.

    Returns:
        The text, with the middle replaced by a note when it is too long.
    """
    if len(text) <= limit:
        return text
    tail = min(OUTPUT_TAIL_CHARACTERS, limit // 4)
    head = limit - tail
    return f"{text[:head]}\n… [{len(text) - limit} characters omitted] …\n{text[-tail:]}"


def describe_value(value: object) -> str | None:
    """Render the value of the last expression the way a notebook would.

    Args:
        value: The value, possibly ``None``.

    Returns:
        Text for the model, or ``None`` when there is nothing to show.
    """
    if value is None:
        return None
    text = value.to_string() if isinstance(value, pd.DataFrame | pd.Series) else repr(to_plain(value))
    return shorten(text, MAX_VALUE_CHARACTERS)


def as_clip(value: object, context: ToolContext) -> Clip:
    """Build a validated clip from the forms model-written code may use.

    Args:
        value: A ``(video_id, start, end)`` sequence, or a mapping with those keys
            and optionally ``caption``, ``phase``, ``score``, or ``similarity``.
        context: Data used to validate the range.

    Returns:
        The clip.

    Raises:
        ValueError: If the value is not a clip or the range is not inside its procedure.
    """
    if isinstance(value, dict):
        fields = to_plain(value)
    elif isinstance(value, list | tuple) and len(value) == len(CLIP_COLUMNS):
        fields = dict(zip(CLIP_COLUMNS, to_plain(value), strict=True))
    else:
        raise ValueError(f"a clip is (video_id, start, end) or a mapping with those keys, not {value!r}")
    start, end = context.corpus.require_clip(str(fields["video_id"]), int(fields["start"]), int(fields["end"]))
    caption = fields.get("caption") or fields.get("phase")
    score = fields.get("score", fields.get("similarity"))
    return Clip(
        video_id=str(fields["video_id"]),
        start=start,
        end=end,
        caption=str(caption).replace("_", " ") if caption else None,
        score=float(score) if score is not None else None,
    )


def as_clips(clips: object, context: ToolContext) -> list[Clip]:
    """Build validated clips from a table or a sequence.

    Args:
        clips: A DataFrame with ``video_id``, ``start``, ``end`` columns, or a sequence of clips.
        context: Data used to validate the ranges.

    Returns:
        The clips.
    """
    records = clips.to_dict("records") if isinstance(clips, pd.DataFrame) else list(clips)
    return [as_clip(record, context) for record in records]


def as_cell(value: object) -> str | float | None:
    """Convert a table value into something the viewer can print.

    Args:
        value: Any scalar or object.

    Returns:
        A number, a string, or ``None`` for missing values.
    """
    value = to_plain(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int | float):
        return round(float(value), 4)
    return str(value)


def build_namespace(context: ToolContext, views: list[View]) -> dict:
    """Assemble everything model-written code can use.

    Args:
        context: The corpus and its similarity index.
        views: List that display functions append to.

    Returns:
        The global namespace for the code.
    """
    corpus = context.corpus

    def pattern_of(instrument: str | None, verb: str | None, target: str | None) -> ActionPattern | None:
        if instrument is None and verb is None and target is None:
            return None
        return ActionPattern(instrument=instrument, verb=verb, target=target)

    def sandbox_search_clips(
        instrument: str | None = None,
        verb: str | None = None,
        target: str | None = None,
        together_with: dict | None = None,
        then: dict | None = None,
        within_seconds: int = 30,
        phase: str | None = None,
        video_ids: list[str] | None = None,
        min_duration: int = 1,
        order: str = "longest",
    ) -> pd.DataFrame:
        return search_clips(
            corpus,
            ActionPattern(instrument=instrument, verb=verb, target=target),
            together_with=ActionPattern(**together_with) if together_with else None,
            then=ActionPattern(**then) if then else None,
            within_seconds=within_seconds,
            phase=phase,
            video_ids=video_ids,
            min_duration=min_duration,
            order=order,
        )

    def sandbox_similar_clips(
        video_id: str,
        start: int,
        end: int,
        limit: int = 5,
        include_same_video: bool = False,
        video_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        return find_similar_clips(
            context.index,
            video_id,
            int(start),
            int(end),
            limit=limit,
            include_same_video=include_same_video,
            video_ids=video_ids,
        )

    def sandbox_typicality(
        video_id: str,
        start: int | None = None,
        end: int | None = None,
        phase: str | None = None,
        definition: str | None = None,
    ) -> dict:
        if start is not None and end is not None:
            report = clip_typicality(context.index, video_id, int(start), int(end))
        elif phase is not None:
            report = phase_typicality(context.index, video_id, phase)
        else:
            report = video_typicality(context.index, video_id)
        return keep_definition(report, definition)

    def sandbox_aggregate(
        group_by: list[str] | str,
        measure: str = "seconds",
        instrument: str | None = None,
        verb: str | None = None,
        target: str | None = None,
        phase: str | None = None,
        video_ids: list[str] | None = None,
        limit: int = 20,
        ascending: bool = False,
    ) -> pd.DataFrame:
        return aggregate(
            corpus,
            [group_by] if isinstance(group_by, str) else list(group_by),
            measure=measure,
            pattern=pattern_of(instrument, verb, target),
            phase=phase,
            video_ids=video_ids,
            limit=limit,
            ascending=ascending,
        )

    def open_view(view: View) -> None:
        if len(views) >= MAX_VIEWS:
            raise ValueError(f"at most {MAX_VIEWS} tabs can be opened per run")
        views.append(view)

    def show_chart(
        title: str,
        x: object,
        y: object,
        kind: str = "bar",
        x_label: str | None = None,
        y_label: str | None = None,
        clips: object = None,
        highlight: object = None,
        stacked: bool = False,
    ) -> None:
        x_values = to_plain(list(x))
        if len(x_values) > MAX_CHART_POINTS:
            raise ValueError(f"a chart takes at most {MAX_CHART_POINTS} points per series; aggregate first")
        if highlight is not None and str(highlight) not in {str(x_value) for x_value in x_values}:
            raise ValueError(f"highlight must be one of the x values, not {highlight!r}")
        if stacked and (kind != "bar" or not isinstance(y, dict)):
            raise ValueError("stacked needs kind='bar' and y as a dict of name -> list")
        point_clips = [None] * len(x_values) if clips is None else list(clips)
        y_by_name = y if isinstance(y, dict) else {None: y}
        series = []
        for name, y_values in y_by_name.items():
            y_values = to_plain(list(y_values))
            if not len(x_values) == len(y_values) == len(point_clips):
                raise ValueError("x, y, and clips must have the same length")
            if not all(isinstance(y_value, int | float) and np.isfinite(y_value) for y_value in y_values):
                raise ValueError("every y value must be a finite number; fill or drop missing values first")
            points = [
                ChartPoint(
                    x=str(x_value) if kind == "bar" or isinstance(x_value, str) else float(x_value),
                    y=float(y_value),
                    clip=as_clip(point_clip, context) if point_clip is not None else None,
                )
                for x_value, y_value, point_clip in zip(x_values, y_values, point_clips, strict=True)
            ]
            series.append(ChartSeries(name=None if name is None else str(name), points=points))
        chart = ChartBlock(
            kind=kind,
            x_label=x_label,
            y_label=y_label,
            series=series,
            highlight=None if highlight is None else str(highlight),
            stacked=bool(stacked),
        )
        open_view(View(title=title, blocks=[chart]))

    def show_table(title: str, table: object) -> None:
        row_df = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
        row_df = row_df.head(MAX_TABLE_ROWS).reset_index(drop=True)
        has_clips = all(column in row_df.columns for column in CLIP_COLUMNS)
        value_columns = [str(column) for column in row_df.columns if not (has_clips and column in CLIP_COLUMNS)]
        row_df.columns = [str(column) for column in row_df.columns]
        rows = []
        for record in row_df.to_dict("records"):
            cells = [as_cell(record[column]) for column in value_columns]
            if has_clips:
                clip_fields = {column: record[column] for column in CLIP_COLUMNS}
                cells.insert(0, as_clip(clip_fields, context))
            elif "video_id" in record:
                video_id = corpus.require_video(str(record["video_id"]))
                whole_video = Clip(video_id=video_id, start=0, end=corpus.duration_by_video[video_id])
                cells[value_columns.index("video_id")] = whole_video
            rows.append(cells)
        columns = (["clip"] if has_clips else []) + value_columns
        open_view(View(title=title, blocks=[TableBlock(columns=columns, rows=rows)]))

    def show_clips(title: str, clips: object, reference: object = None) -> None:
        block = ClipsBlock(
            reference=as_clip(reference, context) if reference is not None else None,
            clips=as_clips(clips, context)[:MAX_VIEW_CLIPS],
        )
        open_view(View(title=title, blocks=[block]))

    def show_video(video_id: str, start: int | None = None, end: int | None = None, title: str | None = None) -> None:
        arguments = {"video_id": video_id, "start": start, "end": end, "title": title}
        open_view(run_tool("show_video", to_plain(arguments), context).views[0])

    def show_comparison(clips: object, title: str | None = None) -> None:
        arguments = {
            "clips": [clip.model_dump(exclude={"score"}) for clip in as_clips(clips, context)],
            "title": title,
        }
        open_view(run_tool("show_comparison", arguments, context).views[0])

    namespace = {
        "__name__": "__main__",
        "np": np,
        "pd": pd,
        "action_span_df": corpus.action_span_df,
        "second_action_df": corpus.second_action_df,
        "second_phase_df": corpus.second_phase_df,
        "phase_span_df": corpus.phase_span_df,
        "video_summary_df": corpus.video_summary_df,
        "search_clips": sandbox_search_clips,
        "similar_clips": sandbox_similar_clips,
        "typicality": sandbox_typicality,
        "aggregate": sandbox_aggregate,
        "video_summary": lambda video_id: video_summary(corpus, video_id),
        "timeline": lambda video_id, start=0, end=None: timeline(corpus, video_id, start, end),
        "show_chart": show_chart,
        "show_table": show_table,
        "show_clips": show_clips,
        "show_video": show_video,
        "show_comparison": show_comparison,
    }
    if corpus.dataset.outside_phase is not None:
        namespace["outside_span_df"] = corpus.outside_span_df
    return namespace


def describe_error(error: BaseException) -> str:
    """Format an exception raised by model-written code.

    Only the frames inside the code are kept, so the model sees its own line
    numbers and not the internals of this module.

    Args:
        error: The exception.

    Returns:
        A short traceback ending in the exception type and message.
    """
    if isinstance(error, SyntaxError):
        return "".join(traceback.format_exception_only(type(error), error)).strip()
    frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == SOURCE_NAME]
    lines = [f"line {frame.lineno}: {frame.line or ''}".rstrip() for frame in frames]
    lines.append("".join(traceback.format_exception_only(type(error), error)).strip())
    if isinstance(error, NameError):
        lines.append(FRESH_START_NOTE)
    return "\n".join(lines)


def execute(code: str, context: ToolContext) -> dict:
    """Run code and report what it printed, returned, opened, and whether it failed.

    Args:
        code: Python source.
        context: The corpus and its similarity index.

    Returns:
        A report with ``output``, ``value``, ``views``, and ``error`` keys.
    """
    views: list[View] = []
    namespace = build_namespace(context, views)
    captured = io.StringIO()
    value, error = None, None
    linecache.cache[SOURCE_NAME] = (len(code), None, code.splitlines(keepends=True), SOURCE_NAME)
    try:
        tree = ast.parse(code, SOURCE_NAME)
        final_expression = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            exec(compile(tree, SOURCE_NAME, "exec"), namespace)
            if final_expression is not None:
                value = eval(compile(ast.Expression(final_expression.value), SOURCE_NAME, "eval"), namespace)
    except BaseException as raised:
        error = describe_error(raised)
    return {
        "output": shorten(captured.getvalue(), MAX_OUTPUT_CHARACTERS),
        "value": describe_value(value) if error is None else None,
        "views": [view.model_dump(mode="json") for view in views],
        "error": error,
    }


def limit_resources() -> None:
    """Cap what the code may consume, in a way it cannot undo.

    Processor time is capped everywhere. Memory, file size, open files, and
    the number of processes and threads are capped on Linux, where the service
    runs; macOS does not enforce them.
    """
    limits = {resource.RLIMIT_CPU: CPU_SECONDS, resource.RLIMIT_CORE: 0}
    if sys.platform == "linux":
        limits |= {
            resource.RLIMIT_AS: MEMORY_BYTES,
            resource.RLIMIT_FSIZE: FILE_BYTES,
            resource.RLIMIT_NOFILE: OPEN_FILES,
            resource.RLIMIT_NPROC: PROCESSES,
        }
    for kind, limit in limits.items():
        resource.setrlimit(kind, (limit, limit))


def main() -> None:
    """Read code from stdin, run it on the dataset named by ``--dataset``, and write the report to ``--report``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpora-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--report", type=Path, required=True)
    arguments = parser.parse_args()

    limit_resources()
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 60)
    np.set_printoptions(legacy="1.25")
    code = sys.stdin.read()
    corpus = load_corpus(arguments.corpora_dir, arguments.dataset)
    report = execute(code, ToolContext(corpus=corpus, index=SimilarityIndex(corpus)))
    arguments.report.write_text(json.dumps(report))


if __name__ == "__main__":
    main()
