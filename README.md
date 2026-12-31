# Surgical Video MCP

A Streamable HTTP [Model Context Protocol](https://modelcontextprotocol.io/) server and interactive video viewer for chatting about surgical videos grounded in 1 Hz frame-level annotations or predictions from specialized vision models.

Works with MCP-compatible agents such as Codex, Claude Code, and Grok Build. Supports inline MCP App rendering (`ui://surgery-mcp/viewer`) as well as a standalone web viewer at `/viewer` for agents that do not render MCP Apps inline.

## Run on your own surgical data

### 1. Get 1 Hz labels

Produce one CSV per procedure (`<VIDEO_ID>.csv`) sampled at 1 frame per second—either by annotating videos directly, or by labeling a subsample, training a specialized surgical vision model (e.g., instrument/phase/triplet detector), and running inference over your recordings.

Each CSV requires `second` (0-indexed integer) and `phase`, plus any subset of `instrument`, `verb`, and `target`. Repeat a `second` across multiple rows when several actions are active at once, and leave action columns blank when no instrument is in view:

```csv
second,phase,instrument,verb,target
0,preparation,grasper,grasp,gallbladder
1,preparation,grasper,grasp,gallbladder
1,preparation,hook,dissect,cystic_duct
2,calot_triangle_dissection,,,
```

For tool-only or tool+gesture datasets, omit `verb` and/or `target`.

### 2. Prepare the corpus and media

Pack your CSVs and MP4 videos into a data directory (install `ffmpeg` first to generate timeline thumbnails):

```bash
uv sync
uv run python scripts/prepare_dataset.py \
  --name my_dataset \
  --title "My Surgical Dataset" \
  --labels-dir ./path/to/csvs \
  --videos-dir ./path/to/mp4s \
  --data-dir ./data
```

Each `<VIDEO_ID>.csv` matches `<VIDEO_ID>.mp4` in `--videos-dir`. Add `--phase-word step` or `--outside-phase out_of_patient` if your workflow uses steps or out-of-patient segments.

### 3. Build the viewer and start the server

```bash
cd viewer && npm ci && npm run build && cd ..
uv run surgery-mcp --data-dir ./data --host 127.0.0.1 --port 8000
```

This serves:
- `/mcp` (and `/mcp/<dataset>`) — Streamable HTTP MCP endpoint
- `/viewer` — standalone interactive video player and procedure explorer
- `/public/datasets/<dataset>` and `/public/media/...` — corpus tracks and video assets

On Linux, install `bubblewrap` (`bwrap`) to isolate the `python` analysis tool automatically (`--sandbox-wrapper /usr/bin/bwrap`). When hosting behind a reverse proxy, pass `--origin https://your-domain.example`.

### 4. Connect your agent

Give your agent (Codex, Claude Code, Grok Build, etc.):

```text
Add http://localhost:8000/mcp as an HTTP MCP server named surgical-video.
```

## Available MCP tools

- `list_datasets` — vocabularies, procedure IDs, and durations
- `browse_videos` — opens the interactive video player and procedure explorer
- `search_clips` — find clips matching an action pattern (with optional `together_with` or `then`)
- `similar_clips` — find stretches in other procedures with similar action patterns
- `typicality` — evaluate whether a clip, phase, or procedure is typical under explicit definitions
- `aggregate` — group and measure seconds, action counts, procedure counts, or time shares
- `video_summary` / `timeline` — procedure overview and chronological action breakdown
- `python` — sandboxed pandas/numpy/scipy analysis with chart, table, and clip-viewer helpers
- `show_video` / `show_clips` / `show_comparison` — open players, clip lists, or side-by-side comparisons
