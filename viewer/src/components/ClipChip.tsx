import type { DragEvent, ReactNode } from "react";

import { writeClipDrag, type ClipRange } from "../domain/clips";
import { selectCorpus, useApp } from "../state/store";
import { openClip } from "../state/workspace";
import { CloseIcon, PlayIcon } from "./icons";

type ClipChipProps = {
  clip: ClipRange;
  label?: string | null;
  tone: "link" | "chip" | "ghost";
  icon?: ReactNode;
  children?: ReactNode;
  onRemove?: () => void;
};

export function ClipChip({ clip, label, tone, icon, children, onRemove }: ClipChipProps) {
  const corpus = useApp(selectCorpus);
  const range = corpus?.label(clip) ?? clip.video_id;
  const text = label ? `${clip.video_id} ${label}` : range;

  const onDragStart = (event: DragEvent<HTMLSpanElement>) => {
    writeClipDrag(event, { ...clip, label: label ?? null }, range);
  };

  return (
    <span className={`clip clip-${tone}`} draggable onDragStart={onDragStart}>
      <button type="button" className="clip-open" title={range} onClick={() => openClip(clip, { play: true })}>
        {icon ?? <PlayIcon size={10} />}
        <span>{children ?? text}</span>
      </button>
      {onRemove !== undefined && (
        <button type="button" className="clip-remove" aria-label="Remove" title="Remove" onClick={onRemove}>
          <CloseIcon size={10} />
        </button>
      )}
    </span>
  );
}
