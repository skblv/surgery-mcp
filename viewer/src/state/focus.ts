import { create } from "zustand";

import type { ClipRange } from "../domain/clips";

export type Focus = { owner: string; clip: ClipRange; selection: ClipRange | null };

export type PlayRequest = { tabKey: string };

type FocusState = { focus: Focus | null; playRequest: PlayRequest | null };

export const useFocus = create<FocusState>(() => ({ focus: null, playRequest: null }));

const positions = new Map<string, number>();
let playhead: number | null = null;

export function claimFocus(focus: Focus): void {
  useFocus.setState({ focus });
}

export function releaseFocus(owner: string): void {
  useFocus.setState((state) => (state.focus?.owner === owner ? { focus: null } : state));
  playhead = null;
}

export function reportPlayhead(second: number): void {
  playhead = second;
}

export function currentPlayhead(): number | null {
  return playhead;
}

export function requestPlay(tabKey: string): void {
  useFocus.setState({ playRequest: { tabKey } });
}

export function takePlayRequest(tabKey: string): boolean {
  if (useFocus.getState().playRequest?.tabKey !== tabKey) {
    return false;
  }
  useFocus.setState({ playRequest: null });
  return true;
}

export function rememberPosition(slot: string, second: number): void {
  positions.set(slot, second);
}

export function recallPosition(slot: string): number | undefined {
  return positions.get(slot);
}
