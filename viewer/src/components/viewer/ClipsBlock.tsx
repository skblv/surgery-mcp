import { useMemo, useRef, useState, type DragEvent } from "react";

import type { Clip, ClipsBlock } from "../../api/types";
import { rangeKey, thumbnailUrl, writeClipDrag, type ClipRange } from "../../domain/clips";
import { recallPosition, rememberPosition, requestPlay } from "../../state/focus";
import { selectCorpus, useApp } from "../../state/store";
import { scrolling } from "../../state/viewport";
import { openComparison } from "../../state/workspace";
import { CompareIcon, PinIcon } from "../icons";
import { Player } from "../player/Player";

type Row = { clip: ClipRange; caption: string | null; score: number | null; pinned: boolean };

type ClipsBlockViewProps = { tabKey: string; slot: string; block: ClipsBlock; primary: boolean };

export function ClipsBlockView({ tabKey, slot, block, primary }: ClipsBlockViewProps) {
  const corpus = useApp(selectCorpus);
  const sectionRef = useRef<HTMLElement>(null);
  const memoryKey = `${tabKey}:${slot}:row`;

  const rows = useMemo(() => {
    const listed: Row[] = [];
    const add = (clip: Clip, pinned: boolean) => {
      const range = corpus?.resolve(clip) ?? null;
      if (range !== null) {
        listed.push({ clip: range, caption: clip.caption ?? null, score: clip.score ?? null, pinned });
      }
    };
    if (block.reference !== null) {
      add(block.reference, true);
    }
    block.clips.forEach((clip) => add(clip, false));
    return listed;
  }, [block, corpus]);

  const [index, setIndex] = useState(() => recallPosition(memoryKey) ?? 0);
  const current = rows[Math.min(index, rows.length - 1)];
  const reference = rows.find((row) => row.pinned);

  const choose = (next: number) => {
    setIndex(next);
    rememberPosition(memoryKey, next);
    requestPlay(tabKey);
    if (useApp.getState().compact) {
      sectionRef.current?.scrollIntoView({ block: "start", behavior: scrolling() });
    }
  };

  if (corpus === null || current === undefined) {
    return null;
  }

  return (
    <section className="clips" ref={sectionRef}>
      <Player key={rangeKey(current.clip)} tabKey={tabKey} slot={slot} clip={current.clip} primary={primary} />
      <ol className="clip-rows">
        {rows.map((row, position) => {
          const label = corpus.label(row.clip);
          const middle = Math.floor((row.clip.start + row.clip.end) / 2);
          const onDragStart = (event: DragEvent<HTMLLIElement>) => {
            writeClipDrag(event, { ...row.clip, label: null }, label);
          };
          return (
            <li
              key={`${position}:${rangeKey(row.clip)}`}
              className={row === current ? "clip-row clip-row-on" : "clip-row"}
              draggable
              onDragStart={onDragStart}
            >
              <button type="button" className="clip-row-open" onClick={() => choose(position)}>
                <img src={thumbnailUrl(row.clip.video_id, middle)} alt="" loading="lazy" draggable={false} />
                <span className="clip-row-text">
                  <span className="clip-row-title">{label}</span>
                  {row.caption !== null && <span className="clip-row-caption">{row.caption}</span>}
                </span>
                {row.pinned && (
                  <span className="clip-row-pin">
                    <PinIcon size={13} />
                  </span>
                )}
                {!row.pinned && row.score !== null && <span className="clip-row-score">{row.score.toFixed(2)}</span>}
              </button>
              {reference !== undefined && !row.pinned && (
                <button
                  type="button"
                  className="icon-button clip-row-compare"
                  aria-label="Compare"
                  title="Compare"
                  onClick={() => openComparison([reference.clip, row.clip])}
                >
                  <CompareIcon size={14} />
                </button>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
