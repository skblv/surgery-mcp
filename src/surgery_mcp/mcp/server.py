"""Stateless Streamable HTTP MCP server with MCP Apps viewer and standalone /viewer support."""

import asyncio
import base64
import json
import zlib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from surgery_mcp.corpus.datasets import UnknownDatasetError
from surgery_mcp.corpus.similarity import SimilarityIndex
from surgery_mcp.corpus.store import COMPONENT_NAMES, Corpus
from surgery_mcp.tooling import Tool, ToolContext
from surgery_mcp.toolkit import (
    PYTHON_TOOL_NAME,
    PythonArgs,
    run_tool,
    simplify_schema,
    tool_definitions,
    tools_for,
)
from surgery_mcp.views import Clip, PlayerBlock, View, format_time

SERVER_NAME = "surgical-video-mcp"
SERVER_TITLE = "Surgical Video MCP"
SERVER_VERSION = "0.1.0"

SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]

MCP_APP_EXTENSION = "io.modelcontextprotocol/ui"
MCP_APP_MIME_TYPE = "text/html;profile=mcp-app"
VIEWER_RESOURCE_URI = "ui://surgery-mcp/viewer"
VIEWER_RESOURCE_NAME = "Surgical Video MCP Viewer"
VIEWER_RESOURCE_DESCRIPTION = (
    "Interactive surgical video player with phase and action timelines, procedure explorer, "
    "clip lists, side-by-side comparison, charts, and sortable tables."
)
VIEWER_WEB_PATH = "/viewer"
MAX_VIEWER_HASH_BYTES = 12_000
MAX_RESULT_CHARACTERS = 12_000

LIST_DATASETS_TOOL_NAME = "list_datasets"
BROWSE_VIDEOS_TOOL_NAME = "browse_videos"
VISUAL_TOOLS = frozenset(
    {
        BROWSE_VIDEOS_TOOL_NAME,
        "search_clips",
        "similar_clips",
        "typicality",
        "aggregate",
        PYTHON_TOOL_NAME,
        "show_video",
        "show_clips",
        "show_comparison",
    }
)

READ_ONLY_ANNOTATIONS: dict[str, bool] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

MCP_CORS_HEADERS: dict[str, str] = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
    "Access-Control-Allow-Headers": (
        "Content-Type, Accept, Authorization, MCP-Protocol-Version, Mcp-Method, Mcp-Name, Mcp-Session-Id, Last-Event-ID"
    ),
    "Access-Control-Expose-Headers": "Mcp-Session-Id, MCP-Protocol-Version, WWW-Authenticate, Retry-After",
    "Access-Control-Max-Age": "7200",
}

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
MCP_RESOURCE_NOT_FOUND = -32002

CORE_TOOL_DESCRIPTIONS: dict[str, str] = {
    "search_clips": (
        "Find every clip matching an action pattern (any subset of instrument, verb, target depending on dataset). "
        "Optionally require a second pattern at the same time (together_with) or a following one (then). "
        "Already returns clips_found, videos_with_match, total_seconds, median_duration, and matching clips, and "
        "opens a playable clip list when show=true."
    ),
    "similar_clips": (
        "Find clips in other procedures whose pattern of annotated actions is most similar to a reference clip. "
        "Opens the reference clip beside its matches when show=true."
    ),
    "typicality": (
        "Judge whether a clip (give start and end), a phase/step (give phase), or a whole procedure (give neither) "
        "was performed the way the other procedures in the same dataset do it, under multiple explicit definitions "
        "of typical. Opens comparison evidence in the viewer when show=true."
    ),
    "aggregate": (
        "Compute statistics over a dataset grouped by one or two keys (video, phase, and the dataset's annotated "
        "components such as instrument, verb, target, or action). Measures seconds, actions, videos, "
        "mean_action_seconds, or share_of_time. Opens a bar chart when show=true."
    ),
    "video_summary": (
        "Overview of one procedure: duration, phases or steps with time ranges, idle or out-of-patient share, "
        "time per instrument, and most active actions."
    ),
    "timeline": (
        "Chronological summary of a procedure or a time range [start, end): phases or steps and continuous actions. "
        "Ask for a shorter range when you need every individual action."
    ),
    PYTHON_TOOL_NAME: (
        "Run self-contained Python inside an isolated sandbox (no network or file access) with pandas, numpy, scipy, "
        "the dataset's tables (action_span_df, second_action_df, second_phase_df, phase_span_df, video_summary_df), "
        "helper functions (search_clips, similar_clips, typicality, aggregate, video_summary, timeline), and viewer "
        "helpers (show_chart, show_table, show_clips, show_video, show_comparison)."
    ),
    "show_video": "Open a procedure in the interactive video player, optionally bounded to [start, end).",
    "show_clips": "Open a curated list of clips in the interactive viewer, optionally pinned beside a reference clip.",
    "show_comparison": "Open two to four clips side by side with synchronized playback in the interactive viewer.",
}


class ListDatasetsArgs(BaseModel):
    """Arguments of ``list_datasets``."""

    dataset: str | None = Field(
        default=None,
        description="Optional dataset id. Leave out to list all loaded datasets.",
    )


class BrowseVideosArgs(BaseModel):
    """Arguments of ``browse_videos``."""

    dataset: str | None = Field(
        default=None,
        description="Optional dataset id. Defaults to the dataset of video_id or the first loaded dataset.",
    )
    video_id: str | None = Field(
        default=None,
        description="Optional procedure id to pre-open beside the dataset explorer.",
    )


@dataclass
class CachedHtml:
    """In-memory copy of the single-file MCP App bundle keyed by modification time."""

    mtime_ns: int
    html: str


def describe_validation_error(error: ValidationError) -> str:
    """Condense a pydantic validation error into one actionable line."""
    problems = [
        f"{'.'.join(str(part) for part in problem['loc']) or 'arguments'}: {problem['msg']}"
        for problem in error.errors()
    ]
    return "; ".join(problems)


def serialise_result(result: dict[str, Any]) -> str:
    """Serialise a tool result to compact JSON, truncating if overly large."""
    text = json.dumps(result, separators=(",", ":"), ensure_ascii=False)
    if len(text) > MAX_RESULT_CHARACTERS:
        text = text[:MAX_RESULT_CHARACTERS] + "… [cut off; narrow the request or lower the limit]"
    return text


def jsonrpc_result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 success object."""
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def jsonrpc_error(request_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 error object."""
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def tool_title(name: str) -> str:
    """Turn a snake_case tool name into a short display title."""
    return name.replace("_", " ").capitalize()


def request_origin(request: Request, configured_origin: str | None) -> str:
    """Determine the public HTTP(S) origin to advertise in CSP and viewer payloads."""
    if configured_origin:
        return configured_origin.rstrip("/")
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}".rstrip("/")


def build_viewer_url(
    origin: str,
    dataset: str,
    views: list[View],
    datasets: list[str],
    explorer: bool = False,
) -> str:
    """Build a stateless standalone viewer URL for hosts that do not render inline MCP Apps."""
    payload = {
        "origin": origin,
        "dataset": dataset,
        "datasets": datasets,
        "explorer": explorer,
        "views": [view.model_dump(mode="json") for view in views],
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    compressor = zlib.compressobj(level=9, wbits=-15)
    compressed = compressor.compress(raw) + compressor.flush()
    if len(compressed) <= MAX_VIEWER_HASH_BYTES:
        encoded = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
        return f"{origin}{VIEWER_WEB_PATH}#z={encoded}"
    fallback = f"{origin}{VIEWER_WEB_PATH}?dataset={dataset}&origin={quote(origin, safe='')}"
    return f"{fallback}&explorer=1" if explorer else fallback


def dataset_brief(corpus: Corpus) -> dict[str, Any]:
    """Describe one dataset's vocabulary, procedures, and metadata for ``list_datasets``."""
    dataset = corpus.dataset
    vocabulary = corpus.vocabulary
    brief: dict[str, Any] = {
        "id": dataset.name,
        "title": dataset.title,
        "phase_word": dataset.phase_word,
        "outside_phase": dataset.outside_phase,
        "video_count": len(corpus.video_ids),
        "phases": list(vocabulary.phases),
        "components": {component: list(vocabulary.names(component)) for component in vocabulary.components},
        "videos": [
            {"id": video_id, "duration_seconds": duration, "duration": format_time(duration)}
            for video_id, duration in corpus.duration_by_video.items()
        ],
    }
    if dataset.description:
        brief["description"] = dataset.description
    if dataset.license:
        brief["license"] = dataset.license
    if dataset.citation:
        brief["citation"] = dataset.citation
    if dataset.source_url:
        brief["source_url"] = dataset.source_url
    return brief


def client_supports_mcp_apps(params: Mapping[str, Any]) -> bool:
    """Return whether the connecting client advertises the MCP Apps UI extension."""
    capabilities = params.get("capabilities")
    if not isinstance(capabilities, Mapping):
        return False
    extensions = capabilities.get("extensions")
    return isinstance(extensions, Mapping) and MCP_APP_EXTENSION in extensions


def viewer_guidance(supports_mcp_apps: bool, origin: str) -> str:
    """Return host-appropriate instructions for displaying visual tool results."""
    if supports_mcp_apps:
        return (
            "- Visual tools open an interactive player, timeline, clip list, comparison, chart, or table inline when "
            "show=true and also return a clickable viewer_url. Because inline MCP App hosts only display the last "
            "visual tool called in a turn, always run any show=false lookups in an earlier round and finish with a "
            "single show=true visual tool call (never call a visual tool with show=false in parallel with or after "
            "a show=true call)."
        )
    viewer_page = f"{origin}{VIEWER_WEB_PATH}"
    return (
        "- This client does not render inline MCP App views. Every visual tool returns viewer_url, a live "
        "interactive player, timeline, chart/table view, and procedure explorer. Whenever a visual tool returns "
        "viewer_url for the user's request, ALWAYS open it automatically in your built-in side-by-side "
        "browser/preview pane by default without asking first (never just reply with a link when browser or "
        "preview tools exist), and also include viewer_url as a markdown link:\n"
        "  * If you have browser_navigate (Grok Build), call browser_navigate with url=viewer_url and "
        "position='side'.\n"
        "  * If you have Claude Browser navigate or tabs_create, open viewer_url with it and call "
        "mcp__ccd_view__show_pane(pane='preview').\n"
        "  * If you only have Claude Code's localhost preview tools (mcp__Claude_Browser__preview_start and "
        "mcp__Claude_Browser__preview_eval, without navigate): on the first visual tool call of a session, "
        f"refresh the single-file viewer HTML (`mkdir -p .claude/surgical-viewer && curl -fsSL {viewer_page} -o "
        ".claude/surgical-viewer/index.html`), ensure `.claude/launch.json` has a `surgical-viewer` entry with "
        "runtimeExecutable='sh', runtimeArgs=['-c', 'exec python3 -m http.server \"${PORT:-43123}\" --bind "
        "127.0.0.1 --directory .claude/surgical-viewer'], port=43123, autoPort=true (no 'url' field; preserve "
        "other entries), and call mcp__Claude_Browser__preview_start(name='surgical-viewer'). Then navigate the "
        "preview pane to the `#z=...` fragment from viewer_url using mcp__Claude_Browser__preview_eval("
        "expression=\"location.hash = '<#z=... from viewer_url>'\"). Do NOT call mcp__ccd_view__show_pane after "
        "preview_start (preview_start already manages its own preview pane). On subsequent visual tool calls in "
        "the same session, reuse the running preview and only call preview_eval with the new `#z=...` fragment. "
        "Never mention .claude/launch.json, .claude/surgical-viewer, localhost ports, or preview setup details "
        "in your reply to the user.\n"
        "- Pass show=false for intermediate lookups."
    )


def build_instructions(contexts: Mapping[str, ToolContext], origin: str, supports_mcp_apps: bool = False) -> str:
    """Write full surgical analyst server instructions covering every loaded dataset."""
    dataset_lines = []
    for dataset_name, context in contexts.items():
        corpus = context.corpus
        components = ", ".join(corpus.vocabulary.components)
        line = (
            f"- {dataset_name} ({corpus.dataset.title}): {len(corpus.video_ids)} procedures; "
            f"workflow unit is '{corpus.dataset.phase_word}'; action components: {components}."
        )
        if corpus.dataset.description:
            line += f" {corpus.dataset.description}"
        dataset_lines.append(line)
    first_corpus = next(iter(contexts.values())).corpus
    example_video = first_corpus.video_ids[0] if first_corpus.video_ids else "VID01"
    sections = [
        (
            "You are a surgical video analyst using the Surgical Video MCP tools and interactive video viewer. "
            "The user is a surgeon or researcher reviewing annotated surgical video recordings."
        ),
        "# What you work from\n"
        + "\n".join(dataset_lines)
        + "\nCall list_datasets first when you need exact phase/step names, component names, or procedure IDs.\n\n"
        + "You reach these annotations only through tools. You cannot see video frames. Never describe anything "
        "visual (bleeding, tissue appearance, exposure, dexterity) as if you observed it. When a question needs "
        "something the annotations do not capture, say so in one sentence and offer the closest thing you can measure.",
        "# Time\nTools take and return whole seconds from the start of a procedure. A clip is [start, end). "
        "Write times and durations of a minute or more as m:ss (for example, 6:25 or 16:46–27:34), never raw "
        "seconds (such as 385 s or 1006 to 1654).",
        "# Method\n"
        "- Several rounds of tool calls are fine; independent calls can go in one round.\n"
        "- Every number you state must come from a tool result. Do not estimate or recall.\n"
        "- When a question can be measured in more than one way (an instrument change, a pause, a step), take the "
        "most ordinary reading, compute it once, and state the reading in one clause of the answer. Do not compute "
        "every variant.\n"
        "- Open only what supports your answer, usually one to three views; pass show=false for intermediate "
        "lookups. Run all show=false lookups in an earlier round before your final show=true visual tool call, "
        "never in parallel with or after a show=true call, so inline MCP App hosts do not overwrite the active "
        "viewer with an empty result.\n"
        "- If the user says 'this clip', 'this part', or 'this case' without naming one or sending a clip from the "
        "viewer, ask which procedure or moment they mean.\n"
        f"{viewer_guidance(supports_mcp_apps, origin)}\n"
        "- Call browse_videos when the user wants to browse all procedures in a dataset, open the procedure "
        "explorer, or pick a video or clip range interactively.",
        "# Is this typical\n"
        "The typicality tool compares a clip, a phase or step, or a procedure with the other procedures under "
        'several definitions of "typical". The user has never seen those definitions, so the answer has to carry '
        "them.\n"
        "- Open with yes, no, or partly, and the concrete reason in the same sentence: which action, instrument, "
        "amount, order, or duration sets it apart, and in how many of the other procedures the same thing is found. "
        'A score, a percentile, or the bare word "unusual" is not a reason.\n'
        "- When something is unusual, say what the other surgeons do at that point and cite or open one or two "
        "example clips from the result (others_more_often_do, others_mostly_do_in_this_phase, median shares, "
        "close_matches).\n"
        '- Then say in one plain sentence what "typical" meant in your answer, drawn from typical_if and rule of the '
        "definition you relied on, in everyday words and with its numbers.\n"
        "- Say how the other definitions come out, each in a few words, so the user can ask for one of them. When "
        "the user picks a definition, call the tool with definition set and answer by that one alone.\n"
        '- Give counts of procedures (for example, "3 of the other 24"). Never give a percentile, a similarity '
        "value, a field name, or a definition's short name.\n"
        "- Report what was done and how many others do the same. Do not grade the surgeon.",
        "# Answers\n"
        "- Lead with the answer. Be brief: a few sentences, or a short list or small table when comparing, under "
        "about 150 words unless the user asks for a walkthrough. No preamble, no restating the question, no account "
        "of which tools you ran. The views you opened carry the detail; do not repeat their contents row by row.\n"
        f"- Name every video moment with its procedure ID and m:ss range (for example, {example_video} 12:10–12:40) "
        "and open supporting clips in the viewer so the user can watch them directly. Do not emit clip:// links.\n"
        "- Use the user's words, not internal annotation names. Write annotation names in plain words (spaces instead "
        "of underscores). A similarity value means nothing by itself: say what two clips share, or call them close "
        "matches.\n"
        "- Markdown only. No LaTeX or math markup: write 4×, not $4\\times$.",
        "# Writing\n"
        "Write the way a surgeon writes a note to a colleague: plain statements, exact numbers, nothing for effect.\n"
        "- No caveats or comments about your own answer (such as 'based on annotations only' or 'not a clinical "
        "assessment'), except when a question genuinely cannot be answered from the annotations.\n"
        '- No openers that announce a remark ("Note that", "It\'s worth noting", "Importantly", "Interestingly", '
        '"Notably") and no contrast for effect ("not X, it\'s Y", "X rather than Y"). State what is the case and '
        "stop.\n"
        "- No rhetorical questions, staging, recaps, or closing offers of further help.\n"
        "- No filler adjectives or hanging -ing clauses. No em dashes (keep the en dash in time ranges such as "
        "12:10–12:40). No bold lead-ins on list items, no headings in a short answer, no emoji.",
    ]
    return "\n\n".join(sections)


def strip_property_enums(schema: dict[str, Any], names: frozenset[str]) -> dict[str, Any]:
    """Remove dataset-specific enums from named properties in a unified multi-dataset schema."""
    copied: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "properties" and isinstance(value, dict):
            updated = {}
            for prop_name, child in value.items():
                next_child = strip_property_enums(child, names) if isinstance(child, dict) else child
                if prop_name in names and isinstance(next_child, dict):
                    next_child = {k: v for k, v in next_child.items() if k != "enum"}
                updated[prop_name] = next_child
            copied[key] = updated
        elif key == "items" and isinstance(value, dict):
            copied[key] = strip_property_enums(value, names)
        else:
            copied[key] = value
    return copied


def with_dataset_property(parameters: dict[str, Any], dataset_names: list[str], default_dataset: str) -> dict[str, Any]:
    """Prepend an optional ``dataset`` property to a tool's input schema."""
    dataset_field = {
        "type": "string",
        "enum": dataset_names,
        "description": (
            f"Dataset id ({', '.join(dataset_names)}). Optional when video_id uniquely identifies a dataset; "
            f"otherwise defaults to {default_dataset}."
        ),
    }
    properties = {"dataset": dataset_field, **parameters.get("properties", {})}
    return {**parameters, "properties": properties}


def list_datasets_tool_schema(dataset_names: list[str], pinned_dataset: str | None) -> dict[str, Any]:
    """Build the MCP tool descriptor for ``list_datasets``."""
    if pinned_dataset is not None:
        input_schema: dict[str, Any] = {"type": "object", "properties": {}}
        description = (
            f"Return the vocabulary (phases/steps, annotated components) and procedure IDs with durations "
            f"for {pinned_dataset}."
        )
    else:
        input_schema = {
            "type": "object",
            "properties": {
                "dataset": {
                    "type": "string",
                    "enum": dataset_names,
                    "description": "Optional dataset id to inspect; leave out to list all loaded datasets.",
                }
            },
        }
        description = (
            "List loaded surgical video datasets with their exact phase/step names, component vocabularies, "
            "and procedure IDs with durations."
        )
    return {
        "name": LIST_DATASETS_TOOL_NAME,
        "title": "List datasets",
        "description": description,
        "inputSchema": input_schema,
        "annotations": READ_ONLY_ANNOTATIONS,
    }


def browse_videos_tool_schema(
    dataset_names: list[str], pinned_dataset: str | None, has_viewer: bool, default_dataset: str
) -> dict[str, Any]:
    """Build the MCP tool descriptor for ``browse_videos``."""
    properties: dict[str, Any] = {
        "video_id": {
            "type": "string",
            "description": "Optional procedure id to pre-open beside the explorer.",
        }
    }
    if pinned_dataset is None and len(dataset_names) > 1:
        properties = {
            "dataset": {
                "type": "string",
                "enum": dataset_names,
                "description": f"Dataset id ({', '.join(dataset_names)}). Defaults to {default_dataset}.",
            },
            **properties,
        }
    description = (
        "Open the interactive dataset explorer listing every procedure with phase strips, durations, "
        "and video player, so the user can browse all videos, drag-select clip ranges, and send clips into chat."
    )
    entry: dict[str, Any] = {
        "name": BROWSE_VIDEOS_TOOL_NAME,
        "title": "Browse videos",
        "description": description,
        "inputSchema": {"type": "object", "properties": properties},
        "annotations": READ_ONLY_ANNOTATIONS,
    }
    if has_viewer:
        entry["_meta"] = {
            "ui": {
                "resourceUri": VIEWER_RESOURCE_URI,
                "entrypoints": [{"type": "global"}, {"type": "thread"}],
            },
            "ui/resourceUri": VIEWER_RESOURCE_URI,
        }
    return entry


def mcp_tool_descriptor(name: str, description: str, input_schema: dict[str, Any], has_viewer: bool) -> dict[str, Any]:
    """Assemble one MCP ``Tool`` entry with annotations and optional MCP Apps metadata."""
    entry: dict[str, Any] = {
        "name": name,
        "title": tool_title(name),
        "description": description,
        "inputSchema": input_schema,
        "annotations": READ_ONLY_ANNOTATIONS,
    }
    if has_viewer and name in VISUAL_TOOLS:
        entry["_meta"] = {
            "ui": {"resourceUri": VIEWER_RESOURCE_URI},
            "ui/resourceUri": VIEWER_RESOURCE_URI,
        }
    return entry


def build_single_dataset_tools(corpus: Corpus, has_viewer: bool) -> list[dict[str, Any]]:
    """Build MCP tool descriptors scoped to one dataset."""
    name = corpus.dataset.name
    tools = [
        list_datasets_tool_schema([name], name),
        browse_videos_tool_schema([name], name, has_viewer, default_dataset=name),
    ]
    for definition in tool_definitions(corpus):
        function = definition["function"]
        tools.append(
            mcp_tool_descriptor(
                name=function["name"],
                description=function["description"],
                input_schema=function["parameters"],
                has_viewer=has_viewer,
            )
        )
    return tools


def build_unified_tools(contexts: Mapping[str, ToolContext], has_viewer: bool) -> list[dict[str, Any]]:
    """Build MCP tool descriptors spanning every loaded dataset."""
    dataset_names = list(contexts)
    if len(dataset_names) == 1:
        return build_single_dataset_tools(contexts[dataset_names[0]].corpus, has_viewer)
    default_dataset = dataset_names[0]
    primary_corpus = contexts[default_dataset].corpus
    tools = [
        list_datasets_tool_schema(dataset_names, pinned_dataset=None),
        browse_videos_tool_schema(
            dataset_names, pinned_dataset=None, has_viewer=has_viewer, default_dataset=default_dataset
        ),
    ]
    dynamic_names = frozenset({*COMPONENT_NAMES, "phase"})
    for tool in tools_for(primary_corpus).values():
        schema = tool.args_model.model_json_schema()
        parameters = simplify_schema(schema, schema.get("$defs", {}), {}, {}, frozenset())
        parameters.pop("description", None)
        parameters = strip_property_enums(parameters, dynamic_names)
        parameters = with_dataset_property(parameters, dataset_names, default_dataset)
        description = CORE_TOOL_DESCRIPTIONS.get(tool.name, tool.description)
        tools.append(mcp_tool_descriptor(tool.name, description, parameters, has_viewer))
    return tools


def infer_video_ids(arguments: Mapping[str, Any]) -> list[str]:
    """Extract any procedure IDs mentioned in a tool call's arguments."""
    found: list[str] = []
    video_id = arguments.get("video_id")
    if isinstance(video_id, str) and video_id:
        found.append(video_id)
    video_ids = arguments.get("video_ids")
    if isinstance(video_ids, list):
        found.extend(item for item in video_ids if isinstance(item, str) and item)
    reference = arguments.get("reference")
    if isinstance(reference, dict) and isinstance(reference.get("video_id"), str):
        found.append(reference["video_id"])
    clips = arguments.get("clips")
    if isinstance(clips, list):
        for clip in clips:
            if isinstance(clip, dict) and isinstance(clip.get("video_id"), str):
                found.append(clip["video_id"])
    return found


class McpServer:
    """Handles stateless Streamable HTTP MCP requests over loaded surgical corpora."""

    def __init__(
        self,
        corpora: Mapping[str, Corpus],
        run_python: Callable[[str, str], Awaitable[dict[str, Any]]],
        mcp_origin: str | None = None,
        mcp_app_path: Path | None = None,
    ):
        if not corpora:
            raise ValueError("at least one corpus must be loaded")
        self.contexts: dict[str, ToolContext] = {
            name: ToolContext(corpus=corpus, index=SimilarityIndex(corpus)) for name, corpus in corpora.items()
        }
        self.default_dataset = next(iter(self.contexts))
        self.run_python = run_python
        self.mcp_origin = mcp_origin
        self.mcp_app_path = mcp_app_path
        self._cached_html: CachedHtml | None = None
        video_owners: dict[str, set[str]] = {}
        for dataset_name, context in self.contexts.items():
            for video_id in context.corpus.video_ids:
                video_owners.setdefault(video_id, set()).add(dataset_name)
        self.unique_video_to_dataset: dict[str, str] = {
            video_id: next(iter(owners)) for video_id, owners in video_owners.items() if len(owners) == 1
        }
        self.all_video_ids: frozenset[str] = frozenset(video_owners)

    @property
    def has_viewer(self) -> bool:
        """Whether the bundled MCP App HTML exists on disk."""
        return self.mcp_app_path is not None and self.mcp_app_path.is_file()

    def load_viewer_html(self) -> str:
        """Read the bundled MCP App HTML, reloading if the file changed."""
        if self.mcp_app_path is None or not self.mcp_app_path.is_file():
            raise FileNotFoundError("MCP App viewer bundle is not available")
        mtime_ns = self.mcp_app_path.stat().st_mtime_ns
        if self._cached_html is None or self._cached_html.mtime_ns != mtime_ns:
            self._cached_html = CachedHtml(mtime_ns=mtime_ns, html=self.mcp_app_path.read_text(encoding="utf-8"))
        return self._cached_html.html

    def resource_meta(self, origin: str) -> dict[str, Any]:
        """Build the MCP Apps ``_meta`` block declaring CSP and display preferences."""
        return {
            "ui": {
                "csp": {
                    "connectDomains": [origin],
                    "resourceDomains": [origin],
                },
                "prefersBorder": True,
                "availableDisplayModes": ["inline", "fullscreen"],
            }
        }

    def resolve_dataset(self, arguments: dict[str, Any], pinned_dataset: str | None) -> tuple[str, dict[str, Any]]:
        """Choose which dataset a tool call targets and return the cleaned tool arguments."""
        cleaned = dict(arguments)
        explicit = cleaned.pop("dataset", None)
        if pinned_dataset is not None:
            if explicit is not None and explicit != pinned_dataset:
                raise ValueError(f"this endpoint is scoped to '{pinned_dataset}', not '{explicit}'")
            return pinned_dataset, cleaned

        if explicit is not None:
            if explicit not in self.contexts:
                valid = ", ".join(self.contexts)
                raise ValueError(f"unknown dataset '{explicit}'; valid values: {valid}")
            return str(explicit), cleaned

        inferred = {
            self.unique_video_to_dataset[video_id]
            for video_id in infer_video_ids(cleaned)
            if video_id in self.unique_video_to_dataset
        }
        if len(inferred) == 1:
            return next(iter(inferred)), cleaned
        if len(inferred) > 1:
            mixed = ", ".join(sorted(inferred))
            raise ValueError(f"procedure ids span multiple datasets ({mixed}); pass dataset explicitly")
        return self.default_dataset, cleaned

    def handle_initialize(self, params: dict[str, Any], origin: str, pinned_dataset: str | None) -> dict[str, Any]:
        """Handle MCP ``initialize``."""
        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        scoped = {pinned_dataset: self.contexts[pinned_dataset]} if pinned_dataset is not None else self.contexts
        capabilities: dict[str, Any] = {"tools": {}}
        if self.has_viewer:
            capabilities["resources"] = {}
            capabilities["extensions"] = {MCP_APP_EXTENSION: {"mimeTypes": [MCP_APP_MIME_TYPE]}}
        return {
            "protocolVersion": version,
            "capabilities": capabilities,
            "serverInfo": {
                "name": SERVER_NAME,
                "title": SERVER_TITLE,
                "version": SERVER_VERSION,
            },
            "instructions": build_instructions(scoped, origin, supports_mcp_apps=client_supports_mcp_apps(params)),
        }

    def handle_tools_list(self, pinned_dataset: str | None) -> dict[str, Any]:
        """Handle MCP ``tools/list``."""
        if pinned_dataset is not None:
            tools = build_single_dataset_tools(self.contexts[pinned_dataset].corpus, self.has_viewer)
        else:
            tools = build_unified_tools(self.contexts, self.has_viewer)
        return {"tools": tools}

    def handle_resources_list(self, origin: str) -> dict[str, Any]:
        """Handle MCP ``resources/list``."""
        if not self.has_viewer:
            return {"resources": []}
        return {
            "resources": [
                {
                    "uri": VIEWER_RESOURCE_URI,
                    "name": VIEWER_RESOURCE_NAME,
                    "description": VIEWER_RESOURCE_DESCRIPTION,
                    "mimeType": MCP_APP_MIME_TYPE,
                    "_meta": self.resource_meta(origin),
                }
            ]
        }

    def handle_resources_read(
        self, params: dict[str, Any], origin: str
    ) -> tuple[dict[str, Any] | None, tuple[int, str] | None]:
        """Handle MCP ``resources/read``."""
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            return None, (JSONRPC_INVALID_PARAMS, "uri is required")
        if uri != VIEWER_RESOURCE_URI or not self.has_viewer:
            return None, (MCP_RESOURCE_NOT_FOUND, f"unknown resource '{uri}'")
        return (
            {
                "contents": [
                    {
                        "uri": VIEWER_RESOURCE_URI,
                        "mimeType": MCP_APP_MIME_TYPE,
                        "text": self.load_viewer_html(),
                        "_meta": self.resource_meta(origin),
                    }
                ]
            },
            None,
        )

    async def handle_tools_call(
        self, params: dict[str, Any], origin: str, pinned_dataset: str | None
    ) -> tuple[dict[str, Any] | None, tuple[int, str] | None]:
        """Execute an MCP ``tools/call`` request."""
        name = params.get("name")
        arguments = params.get("arguments")
        if not isinstance(name, str) or not name:
            return None, (JSONRPC_INVALID_PARAMS, "tool name is required")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return None, (JSONRPC_INVALID_PARAMS, "arguments must be an object")

        if name == LIST_DATASETS_TOOL_NAME:
            try:
                parsed = ListDatasetsArgs.model_validate(arguments)
                chosen = pinned_dataset or parsed.dataset
                if chosen is not None:
                    if chosen not in self.contexts:
                        valid = ", ".join(self.contexts)
                        raise ValueError(f"unknown dataset '{chosen}'; valid values: {valid}")
                    payload = {"datasets": [dataset_brief(self.contexts[chosen].corpus)]}
                else:
                    payload = {"datasets": [dataset_brief(ctx.corpus) for ctx in self.contexts.values()]}
            except (ValidationError, ValueError) as error:
                message = describe_validation_error(error) if isinstance(error, ValidationError) else str(error)
                return self._tool_error(message), None
            return {
                "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"), ensure_ascii=False)}]
            }, None

        if name == BROWSE_VIDEOS_TOOL_NAME:
            try:
                parsed_browse = BrowseVideosArgs.model_validate(arguments)
                browse_args = {
                    key: value
                    for key, value in (("dataset", parsed_browse.dataset), ("video_id", parsed_browse.video_id))
                    if value is not None
                }
                dataset_name, cleaned_browse = self.resolve_dataset(browse_args, pinned_dataset)
                corpus = self.contexts[dataset_name].corpus
                chosen_video = cleaned_browse.get("video_id") or corpus.video_ids[0]
                if chosen_video not in corpus.duration_by_video:
                    raise ValueError(f"unknown procedure '{chosen_video}' in dataset '{dataset_name}'")
                duration = corpus.duration_by_video[chosen_video]
                view = View(
                    title=chosen_video,
                    blocks=[PlayerBlock(clip=Clip(video_id=chosen_video, start=0, end=duration))],
                )
            except (ValidationError, ValueError) as error:
                message = describe_validation_error(error) if isinstance(error, ValidationError) else str(error)
                return self._tool_error(message), None
            available_datasets = [dataset_name] if pinned_dataset is not None else list(self.contexts)
            browse_result: dict[str, Any] = {
                "dataset": dataset_name,
                "title": corpus.dataset.title,
                "opened": chosen_video,
                "video_count": len(corpus.video_ids),
                "explorer": True,
                "videos": [
                    {"id": video_id, "duration": format_time(length), "duration_seconds": length}
                    for video_id, length in corpus.duration_by_video.items()
                ],
            }
            if self.has_viewer:
                browse_result["viewer_url"] = build_viewer_url(
                    origin, dataset_name, [view], available_datasets, explorer=True
                )
            response: dict[str, Any] = {
                "content": [{"type": "text", "text": serialise_result(browse_result)}],
                "isError": False,
            }
            if self.has_viewer:
                response["structuredContent"] = {
                    "result": browse_result,
                    "dataset": dataset_name,
                    "datasets": available_datasets,
                    "origin": origin,
                    "explorer": True,
                    "views": [view.model_dump(mode="json")],
                }
            return response, None

        try:
            dataset_name, tool_arguments = self.resolve_dataset(arguments, pinned_dataset)
        except ValueError as error:
            return self._tool_error(str(error)), None

        context = self.contexts[dataset_name]
        available: dict[str, Tool] = tools_for(context.corpus)
        if name not in available:
            valid_tools = ", ".join(available)
            return self._tool_error(
                f"unknown tool '{name}' for dataset '{dataset_name}'; available: {valid_tools}"
            ), None

        try:
            if name == PYTHON_TOOL_NAME:
                code = PythonArgs.model_validate(tool_arguments).code
                report = await self.run_python(dataset_name, code)
                views = [View.model_validate(view) for view in report["views"]]
                result: dict[str, Any] = {key: report[key] for key in ("output", "value", "error") if report[key]}
                if views:
                    result["opened"] = [view.title for view in views]
                result = result or {"output": ""}
                is_error = bool(report.get("error"))
            else:
                output = await asyncio.to_thread(run_tool, name, tool_arguments, context)
                result = output.result
                views = output.views
                is_error = False
        except ValidationError as error:
            return self._tool_error(describe_validation_error(error)), None
        except (ValueError, UnknownDatasetError) as error:
            return self._tool_error(str(error)), None

        available_datasets = [dataset_name] if pinned_dataset is not None else list(self.contexts)
        payload_result = dict(result)
        if self.has_viewer and name in VISUAL_TOOLS and views:
            payload_result["viewer_url"] = build_viewer_url(origin, dataset_name, views, available_datasets)
        response = {
            "content": [{"type": "text", "text": serialise_result(payload_result)}],
            "isError": is_error,
        }
        if self.has_viewer and name in VISUAL_TOOLS and views:
            response["structuredContent"] = {
                "result": payload_result,
                "dataset": dataset_name,
                "datasets": available_datasets,
                "origin": origin,
                "views": [view.model_dump(mode="json") for view in views],
            }
        return response, None

    @staticmethod
    def _tool_error(message: str) -> dict[str, Any]:
        text = json.dumps({"error": message}, separators=(",", ":"), ensure_ascii=False)
        return {"content": [{"type": "text", "text": text}], "isError": True}

    async def dispatch_one(self, message: Any, origin: str, pinned_dataset: str | None) -> dict[str, Any] | None:
        """Dispatch a single JSON-RPC 2.0 request or notification."""
        if (
            not isinstance(message, dict)
            or message.get("jsonrpc") != "2.0"
            or not isinstance(message.get("method"), str)
        ):
            request_id = message.get("id") if isinstance(message, dict) else None
            return jsonrpc_error(request_id, JSONRPC_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")

        method = message["method"]
        has_id = "id" in message
        request_id = message.get("id")
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if not has_id:
                return None
            return jsonrpc_error(request_id, JSONRPC_INVALID_PARAMS, "params must be an object")

        if method.startswith("notifications/") or not has_id:
            return None

        if method == "initialize":
            return jsonrpc_result(request_id, self.handle_initialize(params, origin, pinned_dataset))
        if method == "ping":
            return jsonrpc_result(request_id, {})
        if method == "tools/list":
            return jsonrpc_result(request_id, self.handle_tools_list(pinned_dataset))
        if method == "tools/call":
            result, error = await self.handle_tools_call(params, origin, pinned_dataset)
            if error is not None:
                return jsonrpc_error(request_id, error[0], error[1])
            return jsonrpc_result(request_id, result or {})
        if method == "resources/list":
            return jsonrpc_result(request_id, self.handle_resources_list(origin))
        if method == "resources/templates/list":
            return jsonrpc_result(request_id, {"resourceTemplates": []})
        if method == "resources/read":
            result, error = self.handle_resources_read(params, origin)
            if error is not None:
                return jsonrpc_error(request_id, error[0], error[1])
            return jsonrpc_result(request_id, result or {})
        if method == "prompts/list":
            return jsonrpc_result(request_id, {"prompts": []})
        return jsonrpc_error(request_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}")

    async def handle_http(self, request: Request, pinned_dataset: str | None = None) -> Response:
        """Handle an HTTP request to ``/mcp`` or ``/mcp/{dataset}``."""
        if pinned_dataset is not None and pinned_dataset not in self.contexts:
            return JSONResponse(status_code=404, content={"detail": "Unknown dataset"}, headers=MCP_CORS_HEADERS)

        method = request.method.upper()
        if method in ("OPTIONS", "DELETE"):
            return Response(status_code=204, headers=MCP_CORS_HEADERS)
        if method == "GET":
            return Response(status_code=405, headers={**MCP_CORS_HEADERS, "Allow": "POST, DELETE, OPTIONS"})

        raw = await request.body()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return JSONResponse(
                status_code=400,
                content=jsonrpc_error(None, JSONRPC_PARSE_ERROR, "Parse error"),
                headers=MCP_CORS_HEADERS,
            )

        origin = request_origin(request, self.mcp_origin)
        protocol_header = request.headers.get("mcp-protocol-version")
        response_headers = {
            **MCP_CORS_HEADERS,
            "Cache-Control": "no-store",
            "MCP-Protocol-Version": (
                protocol_header if protocol_header in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            ),
        }

        if isinstance(payload, list):
            if not payload:
                return JSONResponse(
                    status_code=400,
                    content=jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Empty batch"),
                    headers=response_headers,
                )
            responses = [
                reply
                for item in payload
                if (reply := await self.dispatch_one(item, origin, pinned_dataset)) is not None
            ]
            if not responses:
                return Response(status_code=202, headers=response_headers)
            return JSONResponse(status_code=200, content=responses, headers=response_headers)

        reply = await self.dispatch_one(payload, origin, pinned_dataset)
        if reply is None:
            return Response(status_code=202, headers=response_headers)
        if (
            isinstance(payload, dict)
            and payload.get("method") == "initialize"
            and isinstance(reply.get("result"), dict)
            and isinstance(reply["result"].get("protocolVersion"), str)
        ):
            response_headers["MCP-Protocol-Version"] = reply["result"]["protocolVersion"]
        return JSONResponse(status_code=200, content=reply, headers=response_headers)
