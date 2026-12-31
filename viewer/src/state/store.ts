import { create } from "zustand";

import type { Attachment, StoredView } from "../api/types";
import type { Corpus } from "../domain/corpus";
import { acceptBoolean, acceptNumber, readPref, writePref } from "./prefs";
import { isCompact } from "./viewport";

export type Tab = StoredView & { key: string };

export type Workspace = { tabs: Tab[]; activeKey: string | null };

export type ComposerState = { text: string; attachments: Attachment[]; viewerOff: boolean };

export type Stage = "starting" | "ready" | "shared";

export type SharedSession = { token: string; canContinue: boolean };

export type Notice = { id: number; text: string };

export type Layout = { chatsOpen: boolean; explorerOpen: boolean; split: number };

export type Pane = "chat" | "viewer";

export type AppState = {
  stage: Stage;
  shared: SharedSession | null;
  corpora: Corpus[];
  datasetId: string;
  selectedId: string | null;
  drafts: Record<string, Workspace>;
  composers: Record<string, ComposerState>;
  composerFocus: number;
  notice: Notice | null;
  layout: Layout;
  compact: boolean;
  pane: Pane;
  playbackRate: number;
  fullVideo: boolean;
};

export const PLAYBACK_RATES = [1, 2, 4, 8, 16];

const DEFAULT_PLAYBACK_RATE = 4;
const EMPTY_COMPOSER: ComposerState = { text: "", attachments: [], viewerOff: false };
const EMPTY_WORKSPACE: Workspace = { tabs: [], activeKey: null };

export const useApp = create<AppState>(() => ({
  stage: "starting",
  shared: null,
  corpora: [],
  datasetId: "",
  selectedId: null,
  drafts: {},
  composers: {},
  composerFocus: 0,
  notice: null,
  layout: { chatsOpen: false, explorerOpen: false, split: 0.42 },
  compact: isCompact(),
  pane: "viewer",
  playbackRate: readPref("playback-rate", acceptNumber(1, 16), DEFAULT_PLAYBACK_RATE),
  fullVideo: readPref("full-video", acceptBoolean, true),
}));

export function draftKey(datasetId: string): string {
  return `draft:${datasetId}`;
}

export function draftOf(state: AppState, datasetId: string): Workspace {
  return state.drafts[datasetId] ?? EMPTY_WORKSPACE;
}

export function selectCorpus(state: AppState): Corpus | null {
  return state.corpora.find((corpus) => corpus.id === state.datasetId) ?? null;
}

export function selectWorkspaceKey(state: AppState): string {
  return draftKey(state.datasetId);
}

export function selectWorkspace(state: AppState): Workspace {
  return draftOf(state, state.datasetId);
}

export function selectComposer(state: AppState): ComposerState {
  return state.composers[selectWorkspaceKey(state)] ?? EMPTY_COMPOSER;
}

export function openTabs(workspace: Workspace): Tab[] {
  return workspace.tabs.filter((tab) => !tab.closed);
}

export function activeTab(workspace: Workspace): Tab | null {
  const open = openTabs(workspace);
  return open.find((tab) => tab.key === workspace.activeKey) ?? open.at(-1) ?? null;
}

export function patchWorkspace(_chatId: string | null, change: (workspace: Workspace) => Workspace): void {
  useApp.setState((state) => ({
    drafts: { ...state.drafts, [state.datasetId]: change(draftOf(state, state.datasetId)) },
  }));
}

export function patchComposer(key: string, changes: Partial<ComposerState>): void {
  useApp.setState((state) => ({
    composers: { ...state.composers, [key]: { ...(state.composers[key] ?? EMPTY_COMPOSER), ...changes } },
  }));
}

export function focusComposer(): void {
  useApp.setState((state) => ({ composerFocus: state.composerFocus + 1 }));
}

export function patchLayout(changes: Partial<Layout>): void {
  useApp.setState((state) => ({ layout: { ...state.layout, ...changes } }));
}

export function selectViewerHidden(state: AppState): boolean {
  return state.compact && state.pane === "chat";
}

export function selectReadOnly(state: AppState): boolean {
  return state.shared !== null;
}

export function setPlaybackRate(rate: number): void {
  writePref("playback-rate", rate);
  useApp.setState({ playbackRate: rate });
}

export function setFullVideo(fullVideo: boolean): void {
  writePref("full-video", fullVideo);
  useApp.setState({ fullVideo });
}

let noticeCount = 0;

export function notify(text: string): void {
  noticeCount += 1;
  useApp.setState({ notice: { id: noticeCount, text } });
}

export function dismissNotice(id: number): void {
  useApp.setState((state) => (state.notice?.id === id ? { notice: null } : state));
}

export function report(error: unknown): void {
  console.error(error);
  notify(error instanceof Error ? error.message : "Something went wrong");
}
