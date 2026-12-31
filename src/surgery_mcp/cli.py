"""CLI entrypoint for running the Surgical Video MCP server."""

import argparse
import shutil
from pathlib import Path

import uvicorn

from surgery_mcp.app import create_app


def default_viewer_path() -> Path | None:
    """Locate ``viewer/dist/mcp-app.html`` relative to the repo root or working directory."""
    candidates = [
        Path.cwd() / "viewer" / "dist" / "mcp-app.html",
        Path(__file__).resolve().parents[2] / "viewer" / "dist" / "mcp-app.html",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def main() -> None:
    """Parse CLI arguments and launch the Streamable HTTP MCP server."""
    parser = argparse.ArgumentParser(description="Run the Surgical Video MCP server.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory with corpora/ and media/.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument("--origin", default=None, help="Public origin URL when hosted behind a reverse proxy.")
    parser.add_argument("--viewer-html", type=Path, default=None, help="Path to built viewer/dist/mcp-app.html.")
    parser.add_argument(
        "--sandbox-wrapper",
        type=Path,
        default=None,
        help="Path to bubblewrap (bwrap) binary for isolating the python tool (auto-detected on Linux).",
    )
    parser.add_argument("--no-sandbox", action="store_true", help="Disable bwrap isolation for local development.")
    args = parser.parse_args()

    viewer_path = args.viewer_html or default_viewer_path()
    wrapper = args.sandbox_wrapper
    if wrapper is None and not args.no_sandbox:
        found_bwrap = shutil.which("bwrap")
        wrapper = Path(found_bwrap) if found_bwrap else None

    app = create_app(
        data_dir=args.data_dir,
        mcp_origin=args.origin,
        mcp_app_path=viewer_path,
        sandbox_wrapper=wrapper,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
