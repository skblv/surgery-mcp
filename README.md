# Surgical Video MCP

An [MCP](https://modelcontextprotocol.io/) server and interactive video viewer for analyzing surgical videos from annotations or vision-model predictions. Works with Codex, Claude Code, Grok Build, and other MCP clients, rendering inline in hosts that support MCP Apps and via `/viewer` otherwise.

Live demo (CholecT50, PitVis, AutoLaparo): [surgery.skobelev.me](https://surgery.skobelev.me/).

## Run on your own data

### 1. Format your labels

Create one CSV per procedure (`<VIDEO_ID>.csv`) from human annotations or model predictions at any sampling rate or as time intervals.

- **Time columns** (pick one):
  - `time` (or `timestamp` / `second`): seconds (int or float) or `mm:ss` / `hh:mm:ss`
  - `start` and `end`: segment intervals in seconds or `mm:ss` / `hh:mm:ss`
  - `frame`: 0-based frame index (pass `--fps` in step 2)
- **Label columns**: optional `phase`, plus any subset of `instrument`, `verb`, and `target`.

Repeat a timestamp across rows when multiple actions occur at once, and leave action columns blank when none are in view:

```csv
time,phase,instrument,verb,target
0.0,preparation,grasper,grasp,gallbladder
0.5,preparation,grasper,grasp,gallbladder
0.5,preparation,hook,dissect,cystic_duct
2.0,calot_triangle_dissection,,,
```

Interval CSVs use the same label columns (`start,end,phase,instrument,verb,target`). `prepare_dataset.py` aggregates labels onto 1-second tracks internally.

### 2. Prepare the corpus and media

```bash
uv sync
uv run python scripts/prepare_dataset.py \
  --name my_dataset \
  --title "My Surgical Dataset" \
  --labels-dir ./path/to/csvs \
  --videos-dir ./path/to/mp4s \
  --data-dir ./data
```

Each `<VIDEO_ID>.csv` pairs with `<VIDEO_ID>.mp4` in `--videos-dir`. Omit `--videos-dir` for labels-only analysis; install `ffmpeg` if you want timeline hover thumbnails. Optional flags: `--fps <N>` (for `frame`-indexed CSVs), `--phase-word step`, `--outside-phase <label>`.

### 3. Build the viewer and start the server

```bash
npm --prefix viewer ci && npm --prefix viewer run build
uv run surgery-mcp --data-dir ./data --host 127.0.0.1 --port 8000
```

Endpoints served:
- `/mcp` (or `/mcp/<dataset>` pinned to one dataset) — Streamable HTTP MCP endpoint
- `/viewer` — standalone video player and procedure explorer
- `/public/datasets/<dataset>` and `/public/media/...` — corpus tracks and video assets

On Linux, `bubblewrap` (`bwrap`) is used automatically when installed to isolate the `python` tool. Behind a reverse proxy, pass `--origin https://your-domain.example`.

### 4. Connect your agent

Give your agent (Codex, Claude Code, Grok Build, etc.):

```text
Add http://localhost:8000/mcp as an HTTP MCP server named surgical-video.
```

Hosts that support MCP Apps (such as Codex and Claude Chat) render the video viewer inline automatically. For hosts that do not render MCP Apps inline (such as Claude Code Desktop or Grok Build), the server instructs the agent to open `viewer_url` in its built-in browser/preview pane automatically; if you want your agent to also remember that across sessions in its own config (e.g. `~/.claude/CLAUDE.md`), add:

```text
If you don't render MCP Apps inline, save a preference to always open surgical-video viewer links in your built-in browser/preview pane by default.
```

## Available MCP tools

- `list_datasets` — vocabularies, procedure IDs, and durations
- `browse_videos` — opens the interactive video player and procedure explorer
- `search_clips` — find clips matching an action pattern (with optional `together_with` or `then`)
- `similar_clips` — find stretches in other procedures with similar action patterns
- `typicality` — evaluate whether a clip, phase, or procedure is typical under explicit definitions
- `aggregate` — group and measure seconds, action counts, procedure counts, or time shares
- `video_summary` / `timeline` — procedure overview and chronological action breakdown
- `python` — Python analysis (pandas, numpy, scipy) with chart, table, and clip-viewer helpers
- `show_video` / `show_clips` / `show_comparison` — open players, clip lists, or side-by-side comparisons
