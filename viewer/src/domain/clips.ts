import type { DragEvent } from "react";

import type { Attachment } from "../api/types";

export type ClipRange = { video_id: string; start: number; end: number };

export type ClipAddress = { video_id: string; start: number | null; end: number | null };

export const CLIP_MIME = "application/x-surgery-clip";

const CLIP_ADDRESS = /^clip:\/\/([A-Za-z0-9]+)(?:\/(\d+)-(\d+))?\/?$/;
const THUMBNAIL_STRIDE_SECONDS = 5;
const THUMBNAIL_INDEX_DIGITS = 5;

export function sameRange(first: ClipRange, second: ClipRange): boolean {
  return first.video_id === second.video_id && first.start === second.start && first.end === second.end;
}

export function rangeKey(range: ClipRange): string {
  return `${range.video_id}:${range.start}-${range.end}`;
}

export function parseClipAddress(href: string): ClipAddress | null {
  const match = CLIP_ADDRESS.exec(href.trim());
  if (match === null || match[1] === undefined) {
    return null;
  }
  const hasRange = match[2] !== undefined && match[3] !== undefined;
  return {
    video_id: match[1],
    start: hasRange ? Number(match[2]) : null,
    end: hasRange ? Number(match[3]) : null,
  };
}

let mediaRoot = "media/";
let mediaBase: string | null = null;

export function serveSharedMedia(token: string): void {
  mediaBase = null;
  mediaRoot = `media/shared/${token}/`;
  fullVideoChecks.clear();
}

export function setMediaBase(baseUrl: string): void {
  mediaBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  fullVideoChecks.clear();
}

function mediaUrl(path: string): string {
  if (mediaBase !== null) {
    return new URL(path, mediaBase).href;
  }
  return new URL(`${mediaRoot}${path}`, document.baseURI).href;
}

export function playlistUrl(videoId: string): string {
  return mediaUrl(`hls/${videoId}/index.m3u8`);
}

export function fullVideoUrl(videoId: string): string {
  return mediaUrl(`full/${videoId}/video.mp4`);
}

const FIRST_BYTE = { headers: { Range: "bytes=0-0" } };
const fullVideoChecks = new Map<string, Promise<boolean>>();

export function hasFullVideo(videoId: string): Promise<boolean> {
  const known = fullVideoChecks.get(videoId);
  if (known !== undefined) {
    return known;
  }
  const check = fetch(fullVideoUrl(videoId), FIRST_BYTE).then(async (response) => {
    await response.body?.cancel();
    if (response.ok) {
      return true;
    }
    if (response.status === 404) {
      return false;
    }
    throw new Error(`Full video of ${videoId} answered ${response.status}`);
  });
  check.catch(() => fullVideoChecks.delete(videoId));
  fullVideoChecks.set(videoId, check);
  return check;
}

export function thumbnailUrl(videoId: string, second: number): string {
  const index = Math.floor(Math.max(0, second) / THUMBNAIL_STRIDE_SECONDS);
  return mediaUrl(`thumbs/${videoId}/${String(index).padStart(THUMBNAIL_INDEX_DIGITS, "0")}.jpg`);
}

export function writeClipDrag(event: DragEvent, clip: Attachment, text: string): void {
  event.dataTransfer.setData(CLIP_MIME, JSON.stringify(clip));
  event.dataTransfer.setData("text/plain", text);
  event.dataTransfer.effectAllowed = "copy";
}

export function carriesClip(event: DragEvent): boolean {
  return event.dataTransfer.types.includes(CLIP_MIME);
}

export function readClipDrag(event: DragEvent): Attachment | null {
  const raw = event.dataTransfer.getData(CLIP_MIME);
  if (raw === "") {
    return null;
  }
  const value = JSON.parse(raw) as Partial<Attachment>;
  if (typeof value.video_id !== "string" || typeof value.start !== "number" || typeof value.end !== "number") {
    return null;
  }
  return {
    video_id: value.video_id,
    start: value.start,
    end: value.end,
    label: typeof value.label === "string" ? value.label : null,
  };
}
