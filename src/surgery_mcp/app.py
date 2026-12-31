"""Standalone FastAPI application serving the Surgical Video MCP server and viewer."""

import re
from collections.abc import Iterable
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from surgery_mcp.corpus.statistics import player_tracks
from surgery_mcp.corpus.store import Corpus, load_all_corpora
from surgery_mcp.mcp.server import McpServer
from surgery_mcp.sandbox.process import make_run_python

PUBLIC_CACHE_SECONDS = 86_400
MEDIA_FILE_PATTERN = re.compile(
    r"^(?P<kind>hls|thumbs|full)/(?P<video_id>[A-Za-z0-9_-]+)/(?P<name>[A-Za-z0-9_][A-Za-z0-9_.-]*)$"
)
PUBLIC_CORS_HEADERS: dict[str, str] = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Range",
    "Access-Control-Expose-Headers": "Content-Range, Content-Length, Accept-Ranges",
    "Access-Control-Max-Age": "86400",
    "Cross-Origin-Resource-Policy": "cross-origin",
}


def dataset_data(corpus: Corpus, video_ids: Iterable[str] | None = None) -> dict:
    """Serialize dataset vocabulary and per-procedure tracks for the interactive viewer."""
    dataset, vocabulary = corpus.dataset, corpus.vocabulary
    selected = corpus.video_ids if video_ids is None else [corpus.require_video(video_id) for video_id in video_ids]
    videos = []
    for video_id in selected:
        tracks = player_tracks(corpus, video_id)
        video_fields = ("duration", "phases", "phase_spans", "actions")
        videos.append({"id": video_id, **{name: tracks[name] for name in video_fields}})
    payload: dict[str, object] = {
        "id": dataset.name,
        "title": dataset.title,
        "phase_word": dataset.phase_word,
        "outside_phase": corpus.outside_phase_id,
        "vocabulary": {
            "components": list(vocabulary.components),
            "names": {component: list(vocabulary.names(component)) for component in vocabulary.components},
            "phases": list(vocabulary.phases),
            "actions": vocabulary.action_components.tolist(),
        },
        "videos": videos,
    }
    if dataset.license:
        payload["license"] = dataset.license
    if dataset.citation:
        payload["citation"] = dataset.citation
    if dataset.source_url:
        payload["source_url"] = dataset.source_url
    return payload


def create_app(
    data_dir: Path,
    mcp_origin: str | None = None,
    mcp_app_path: Path | None = None,
    sandbox_wrapper: Path | None = None,
    sandbox_scratch_dir: Path | None = None,
) -> FastAPI:
    """Build the FastAPI app for a data directory containing ``corpora/`` and ``media/``."""
    corpora_dir = data_dir / "corpora"
    media_dir = data_dir / "media"
    corpora = load_all_corpora(corpora_dir)
    if not corpora:
        raise RuntimeError(f"No .npz datasets found in {corpora_dir}. Run scripts/prepare_dataset.py first.")

    run_python = make_run_python(corpora_dir, wrapper=sandbox_wrapper, scratch_dir=sandbox_scratch_dir)
    mcp_server = McpServer(
        corpora=corpora,
        run_python=run_python,
        mcp_origin=mcp_origin,
        mcp_app_path=mcp_app_path,
    )

    app = FastAPI(title="Surgical Video MCP", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.mcp = mcp_server

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "datasets": list(corpora), "viewer": mcp_server.has_viewer}

    @app.api_route("/mcp", methods=["GET", "POST", "DELETE", "OPTIONS"])
    async def mcp_endpoint(request: Request) -> Response:
        return await mcp_server.handle_http(request)

    @app.api_route("/mcp/{dataset_name}", methods=["GET", "POST", "DELETE", "OPTIONS"])
    async def mcp_dataset_endpoint(dataset_name: str, request: Request) -> Response:
        return await mcp_server.handle_http(request, pinned_dataset=dataset_name)

    @app.get("/viewer")
    def viewer_page() -> HTMLResponse:
        if not mcp_server.has_viewer:
            raise HTTPException(
                status_code=404,
                detail="Viewer bundle not built. Run: cd viewer && npm ci && npm run build",
            )
        return HTMLResponse(content=mcp_server.load_viewer_html(), headers={"Cache-Control": "no-cache"})

    @app.options("/public/datasets/{dataset_id}")
    def public_dataset_options(dataset_id: str) -> Response:
        return Response(status_code=204, headers=PUBLIC_CORS_HEADERS)

    @app.get("/public/datasets/{dataset_id}")
    def public_dataset(dataset_id: str, videos: str | None = None) -> JSONResponse:
        if dataset_id not in corpora:
            return JSONResponse(status_code=404, content={"detail": "Not found"}, headers=PUBLIC_CORS_HEADERS)
        requested_ids: list[str] | None = None
        if videos is not None:
            requested_ids = list(dict.fromkeys(part.strip() for part in videos.split(",") if part.strip()))
        try:
            payload = dataset_data(corpora[dataset_id], requested_ids)
        except ValueError as error:
            return JSONResponse(status_code=400, content={"detail": str(error)}, headers=PUBLIC_CORS_HEADERS)
        headers = {**PUBLIC_CORS_HEADERS, "Cache-Control": f"public, max-age={PUBLIC_CACHE_SECONDS}"}
        return JSONResponse(content=payload, headers=headers)

    @app.options("/public/media/{file_path:path}")
    def public_media_options(file_path: str) -> Response:
        return Response(status_code=204, headers=PUBLIC_CORS_HEADERS)

    @app.get("/public/media/{file_path:path}")
    def public_media(file_path: str) -> FileResponse:
        match = MEDIA_FILE_PATTERN.fullmatch(file_path)
        if match is None or match["video_id"] not in mcp_server.all_video_ids:
            raise HTTPException(status_code=404, detail="Not found")
        resolved = (media_dir / file_path).resolve()
        if not resolved.is_relative_to(media_dir.resolve()) or not resolved.is_file():
            raise HTTPException(status_code=404, detail="Not found")
        response = FileResponse(resolved)
        for header_name, header_value in PUBLIC_CORS_HEADERS.items():
            response.headers[header_name] = header_value
        response.headers["Cache-Control"] = f"public, max-age={PUBLIC_CACHE_SECONDS}"
        return response

    return app
