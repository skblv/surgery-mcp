import type { Block, Clip, NewView, Prompt, TableCell } from "../api/types";
import { assertNever } from "../domain/assert";
import type { ClipRange } from "../domain/clips";
import { formatTime } from "../domain/time";

export type ViewerPayload = {
  dataset: string;
  datasets: string[];
  origin: string;
  explorer: boolean;
  views: NewView[];
};

const DEFAULT_DATASETS = ["cholect50", "pitvis", "autolaparo"];

const DATASET_TITLES: Record<string, string> = {
  cholect50: "CholecT50",
  pitvis: "PitVis",
  autolaparo: "AutoLaparo",
};

export function datasetTitle(datasetId: string): string {
  return (
    DATASET_TITLES[datasetId] ??
    datasetId
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (ch) => ch.toUpperCase())
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isClipCell(cell: TableCell): cell is Clip {
  return isRecord(cell) && "video_id" in cell;
}

function isPromptCell(cell: TableCell): cell is Prompt {
  return isRecord(cell) && "prompt" in cell;
}

function collectBlockVideoIds(block: Block, seen: Set<string>): void {
  switch (block.type) {
    case "player":
      seen.add(block.clip.video_id);
      return;
    case "clips":
      if (block.reference !== null) {
        seen.add(block.reference.video_id);
      }
      for (const clip of block.clips) {
        seen.add(clip.video_id);
      }
      return;
    case "compare":
      for (const clip of block.clips) {
        seen.add(clip.video_id);
      }
      return;
    case "chart":
      for (const series of block.series) {
        for (const point of series.points) {
          if (point.clip !== null) {
            seen.add(point.clip.video_id);
          }
        }
      }
      return;
    case "table":
      for (const row of block.rows) {
        for (const cell of row) {
          if (isClipCell(cell)) {
            seen.add(cell.video_id);
          } else if (isPromptCell(cell) && cell.clip !== null) {
            seen.add(cell.clip.video_id);
          }
        }
      }
      return;
    default:
      assertNever(block);
  }
}

export function collectVideoIds(views: NewView[]): string[] {
  const seen = new Set<string>();
  for (const view of views) {
    for (const block of view.blocks) {
      collectBlockVideoIds(block, seen);
    }
  }
  return [...seen];
}

function parseDatasetList(raw: unknown, fallbackDataset: string): string[] {
  if (Array.isArray(raw)) {
    const cleaned = raw.filter((item): item is string => typeof item === "string" && item.length > 0);
    if (cleaned.length > 0) {
      return cleaned.includes(fallbackDataset) ? cleaned : [fallbackDataset, ...cleaned];
    }
  }
  return [fallbackDataset];
}

export function parseViewerPayload(result: { structuredContent?: unknown; _meta?: unknown }): ViewerPayload | null {
  const candidate = isRecord(result.structuredContent)
    ? result.structuredContent
    : isRecord(result._meta) && isRecord(result._meta.surgery_mcp)
      ? result._meta.surgery_mcp
      : null;
  if (candidate === null) {
    return null;
  }
  const { dataset, origin, views, datasets, explorer } = candidate;
  if (typeof dataset !== "string" || typeof origin !== "string" || !Array.isArray(views)) {
    return null;
  }
  return {
    dataset,
    datasets: parseDatasetList(datasets, dataset),
    origin: origin.replace(/\/+$/, ""),
    explorer: explorer === true,
    views: views as NewView[],
  };
}

function decodeBase64UrlBytes(encoded: string): Uint8Array<ArrayBuffer> {
  const normalized = encoded.replace(/-/g, "+").replace(/_/g, "/");
  const padding = "=".repeat((4 - (normalized.length % 4)) % 4);
  const binary = atob(normalized + padding);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

async function inflateRaw(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return await new Response(stream).text();
}

function isLocalhostOrigin(origin: string): boolean {
  try {
    const parsed = new URL(origin);
    return parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1";
  } catch {
    return false;
  }
}

function resolveStandaloneOrigin(candidate: unknown, fallback: string): string {
  const cleanFallback = fallback.replace(/\/+$/, "");
  if (typeof candidate !== "string") {
    return cleanFallback;
  }
  try {
    const parsed = new URL(candidate.trim());
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return cleanFallback;
    }
    const cleanCandidate = parsed.origin.replace(/\/+$/, "");
    return isLocalhostOrigin(cleanFallback) || cleanCandidate === cleanFallback ? cleanCandidate : cleanFallback;
  } catch {
    return cleanFallback;
  }
}

export async function parseStandalonePayload(origin: string, hash: string, search: string): Promise<ViewerPayload> {
  const cleanOrigin = origin.replace(/\/+$/, "");
  const trimmedHash = hash.startsWith("#") ? hash.slice(1) : hash;
  if (trimmedHash.startsWith("z=")) {
    const jsonText = await inflateRaw(decodeBase64UrlBytes(trimmedHash.slice(2)));
    const parsed: unknown = JSON.parse(jsonText);
    if (!isRecord(parsed) || typeof parsed.dataset !== "string" || !Array.isArray(parsed.views)) {
      throw new Error("Invalid viewer link payload");
    }
    return {
      dataset: parsed.dataset,
      datasets: parseDatasetList(parsed.datasets, parsed.dataset),
      origin: resolveStandaloneOrigin(parsed.origin, cleanOrigin),
      explorer: parsed.explorer === true,
      views: parsed.views as NewView[],
    };
  }

  const params = new URLSearchParams(search);
  const resolvedOrigin = resolveStandaloneOrigin(params.get("origin"), cleanOrigin);
  const dataset = params.get("dataset") || "cholect50";
  const videoId = params.get("video");
  const startRaw = params.get("start");
  const endRaw = params.get("end");
  const views: NewView[] = [];
  if (videoId !== null && videoId.trim() !== "") {
    const start = startRaw !== null ? Math.max(0, Number(startRaw)) : 0;
    const end = endRaw !== null ? Math.max(start + 1, Number(endRaw)) : 0;
    if (Number.isFinite(start) && Number.isFinite(end) && end > start) {
      views.push({
        title: `${videoId} ${formatTime(start)}–${formatTime(end)}`,
        blocks: [{ type: "player", clip: { video_id: videoId, start, end, caption: null, score: null } }],
      });
    } else {
      views.push({
        title: videoId,
        blocks: [{ type: "player", clip: { video_id: videoId, start: 0, end: 1, caption: null, score: null } }],
      });
    }
  }
  return {
    dataset,
    datasets: DEFAULT_DATASETS.includes(dataset) ? DEFAULT_DATASETS : [dataset, ...DEFAULT_DATASETS],
    origin: resolvedOrigin,
    explorer: params.get("explorer") !== "0",
    views,
  };
}

export function formatPromptForHost(prompt: Prompt): string {
  if (prompt.clip === null) {
    return prompt.prompt;
  }
  const { video_id, start, end } = prompt.clip;
  return `${prompt.prompt} (${video_id} ${formatTime(start)}–${formatTime(end)}, seconds ${start}–${end})`;
}

export function formatClipForHost(
  datasetId: string,
  clip: ClipRange,
  label: string | null,
  wholeDuration?: number,
): string {
  const isWhole = wholeDuration !== undefined && clip.start === 0 && clip.end >= wholeDuration;
  if (isWhole) {
    return `Look at ${clip.video_id} in ${datasetId} (full procedure, 0:00–${formatTime(clip.end)}).`;
  }
  const tag = label !== null && label.trim() !== "" ? ` (${label})` : "";
  return `Look at clip ${clip.video_id} ${formatTime(clip.start)}–${formatTime(clip.end)}${tag} in ${datasetId} (seconds ${clip.start}–${clip.end}).`;
}
