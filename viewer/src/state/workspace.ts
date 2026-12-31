import type { Attachment, Block, NewView } from "../api/types";
import { assertNever } from "../domain/assert";
import { rangeKey, type ClipRange } from "../domain/clips";
import { requestPlay } from "./focus";
import { activeTab, openTabs, patchWorkspace, selectCorpus, selectWorkspace, useApp, type Tab } from "./store";

export const MAX_DRAFT_TABS = 12;

const MAX_TITLE_CHARACTERS = 200;
let localTabCount = 0;
let clipAttachHandler: ((clip: Attachment) => void) | null = null;

export function setClipAttachHandler(handler: ((clip: Attachment) => void) | null): void {
  clipAttachHandler = handler;
}

export function hasClipAttachHandler(): boolean {
  return clipAttachHandler !== null;
}

function signature(blocks: Block[]): string | null {
  const parts: string[] = [];
  for (const block of blocks) {
    switch (block.type) {
      case "player":
        parts.push(`player:${rangeKey(block.clip)}`);
        break;
      case "compare":
        parts.push(`compare:${block.clips.map(rangeKey).join(",")}`);
        break;
      case "clips":
      case "chart":
      case "table":
        return null;
      default:
        return assertNever(block);
    }
  }
  return parts.join("|");
}

type OpenOptions = { play?: boolean; background?: boolean };

export function openView(view: NewView, options: OpenOptions = {}): void {
  const state = useApp.getState();
  const wanted = signature(view.blocks);
  const existing =
    wanted === null
      ? undefined
      : openTabs(selectWorkspace(state)).find((tab) => signature(tab.blocks) === wanted);

  let key: string;
  if (existing !== undefined) {
    key = existing.key;
    activateTab(key);
  } else {
    localTabCount += 1;
    key = `local-${localTabCount}`;
    const saved: NewView = { title: view.title.slice(0, MAX_TITLE_CHARACTERS), blocks: view.blocks };
    const tab: Tab = { ...saved, key, id: "", created_at: new Date().toISOString(), closed: false };
    patchWorkspace(null, (workspace) => {
      const kept = workspace.tabs.slice(-(MAX_DRAFT_TABS - 1));
      return { tabs: [...kept, tab], activeKey: key };
    });
  }
  if (options.play === true) {
    requestPlay(key);
  }
}

export function openClip(range: ClipRange, options: OpenOptions = {}): void {
  const corpus = selectCorpus(useApp.getState());
  if (corpus === null) {
    return;
  }
  const clip = { video_id: range.video_id, start: range.start, end: range.end, caption: null, score: null };
  openView({ title: corpus.label(range), blocks: [{ type: "player", clip }] }, options);
}

export function openComparison(ranges: ClipRange[]): void {
  const clips = ranges.map((range) => ({
    video_id: range.video_id,
    start: range.start,
    end: range.end,
    caption: null,
    score: null,
  }));
  const title = ranges.map((range) => range.video_id).join(" vs ");
  openView({ title, blocks: [{ type: "compare", clips }] });
}

export function activateTab(key: string): void {
  patchWorkspace(null, (workspace) => ({ ...workspace, activeKey: key }));
}

export function closeTab(key: string): void {
  patchWorkspace(null, (workspace) => {
    const open = openTabs(workspace);
    const index = open.findIndex((tab) => tab.key === key);
    if (index < 0) {
      return workspace;
    }
    const neighbour = open[index + 1] ?? open[index - 1] ?? null;
    const wasActive = activeTab(workspace)?.key === key;
    const tabs = workspace.tabs.filter((tab) => tab.key !== key);
    return { tabs, activeKey: wasActive ? (neighbour?.key ?? null) : workspace.activeKey };
  });
}

export function attachClip(clip: Attachment): void {
  if (clipAttachHandler !== null) {
    clipAttachHandler(clip);
  }
}
