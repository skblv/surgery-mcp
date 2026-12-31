"""End-to-end tests for preparing a custom dataset and serving it over Surgical Video MCP."""

import base64
import json
import subprocess
import sys
import zlib
from pathlib import Path

from fastapi.testclient import TestClient

from surgery_mcp.app import create_app


def write_sample_labels(labels_dir: Path) -> None:
    labels_dir.mkdir(parents=True, exist_ok=True)
    for case_idx in range(1, 5):
        rows = ["second,phase,instrument,verb,target"]
        for sec in range(30):
            phase = "preparation" if sec < 8 else ("dissection" if sec < 22 else "closure")
            if sec < 8:
                rows.append(f"{sec},{phase},grasper,grasp,tissue")
            elif sec < 22:
                rows.append(f"{sec},{phase},grasper,retract,tissue")
                if case_idx == 1 and 12 <= sec < 18:
                    rows.append(f"{sec},{phase},bipolar,coagulate,vessel")
                else:
                    rows.append(f"{sec},{phase},hook,dissect,duct")
            else:
                rows.append(f"{sec},{phase},,,")
        (labels_dir / f"CASE0{case_idx}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def rpc(client: TestClient, method: str, params: dict | None = None, req_id: int = 1) -> dict:
    body: dict = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        body["params"] = params
    response = client.post("/mcp", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_prepare_and_query_custom_dataset(tmp_path: Path) -> None:
    labels_dir = tmp_path / "labels"
    data_dir = tmp_path / "data"
    write_sample_labels(labels_dir)

    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_dataset.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--name",
            "demo_cases",
            "--title",
            "Demo Cases",
            "--labels-dir",
            str(labels_dir),
            "--data-dir",
            str(data_dir),
        ],
        check=True,
    )

    viewer_html = tmp_path / "mcp-app.html"
    viewer_html.write_text("<!doctype html><html><body>viewer</body></html>", encoding="utf-8")

    app = create_app(data_dir=data_dir, mcp_origin="http://localhost:8000", mcp_app_path=viewer_html)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "datasets": ["demo_cases"], "viewer": True}
        assert "viewer" in client.get("/viewer").text

        init = rpc(client, "initialize", {"protocolVersion": "2025-11-25"})["result"]
        assert "demo_cases" in init["instructions"]

        tools = {tool["name"]: tool for tool in rpc(client, "tools/list")["result"]["tools"]}
        assert {"list_datasets", "browse_videos", "search_clips", "typicality", "aggregate", "python"} <= set(tools)

        listed = rpc(client, "tools/call", {"name": "list_datasets", "arguments": {}})["result"]
        parsed_listed = json.loads(listed["content"][0]["text"])
        assert parsed_listed["datasets"][0]["id"] == "demo_cases"
        assert parsed_listed["datasets"][0]["video_count"] == 4

        browse = rpc(client, "tools/call", {"name": "browse_videos", "arguments": {"video_id": "CASE01"}})["result"]
        assert browse["isError"] is False
        browse_data = json.loads(browse["content"][0]["text"])
        assert browse_data["viewer_url"].startswith("http://localhost:8000/viewer#z=")
        encoded = browse_data["viewer_url"].split("#z=", 1)[1]
        padded = encoded + "=" * (-len(encoded) % 4)
        decoded = json.loads(zlib.decompress(base64.urlsafe_b64decode(padded), wbits=-15))
        assert decoded["dataset"] == "demo_cases"
        assert decoded["explorer"] is True

        search = rpc(
            client,
            "tools/call",
            {"name": "search_clips", "arguments": {"pattern": {"instrument": "bipolar", "verb": "coagulate"}}},
        )["result"]
        assert search["isError"] is False
        assert json.loads(search["content"][0]["text"])["clips_found"] == 1

        typ = rpc(
            client,
            "tools/call",
            {"name": "typicality", "arguments": {"video_id": "CASE01", "start": 12, "end": 18}},
        )["result"]
        assert typ["isError"] is False

        py = rpc(
            client,
            "tools/call",
            {"name": "python", "arguments": {"code": "len(video_summary_df)"}},
        )["result"]
        assert py["isError"] is False
        assert json.loads(py["content"][0]["text"])["value"] == "4"

        ds_resp = client.get("/public/datasets/demo_cases")
        assert ds_resp.status_code == 200
        assert len(ds_resp.json()["videos"]) == 4
