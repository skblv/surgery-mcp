import { useEffect, useRef, useState, type CSSProperties, type DragEvent, type PointerEvent } from "react";

import type { Video } from "../../api/types";
import { thumbnailUrl, writeClipDrag, type ClipRange } from "../../domain/clips";
import type { Corpus } from "../../domain/corpus";
import { timeStep } from "../../domain/scale";
import { formatTime } from "../../domain/time";
import { PlusIcon } from "../icons";

export type Span = [from: number, to: number];

const MOUSE_DRAG_PIXELS = 4;
const TOUCH_DRAG_PIXELS = 10;
const MIN_SPAN_SECONDS = 20;
const ZOOM_SENSITIVITY = 0.01;
const RULER_TICKS = 6;
const PREVIEW_HALF_WIDTH = 76;
const ROOMY_LANES = 8;

export function fitSpan(from: number, to: number, duration: number): Span {
  const shortest = Math.min(MIN_SPAN_SECONDS, duration);
  const length = Math.min(duration, Math.max(shortest, to - from));
  const start = Math.min(Math.max(0, from), duration - length);
  return [start, start + length];
}

type BarProps = { start: number; end: number; span: Span; className: string; color?: string };

function Bar({ start, end, span, className, color }: BarProps) {
  const [from, to] = span;
  const left = Math.max(start, from);
  const right = Math.min(end, to);
  if (right <= left) {
    return null;
  }
  const scale = 100 / (to - from);
  const style = { left: `${(left - from) * scale}%`, width: `${(right - left) * scale}%`, background: color };
  return <span className={className} style={style} />;
}

type Hover = { second: number; x: number; width: number };

type Drag = { anchor: number; x: number; moved: boolean; before: Span | null };

type Spread = { distance: number; middle: number };

type Pinch = Spread & { span: Span };

function spreadOf(touches: Map<number, number>): Spread | null {
  const [near, far] = [...touches.values()];
  if (near === undefined || far === undefined) {
    return null;
  }
  return { distance: Math.max(1, Math.abs(near - far)), middle: (near + far) / 2 };
}

type TimelineProps = {
  corpus: Corpus;
  video: Video;
  clip: ClipRange;
  span: Span;
  second: number;
  selection: Span | null;
  onSpan: (span: Span) => void;
  onSeek: (second: number) => void;
  onSelect: (selection: Span | null) => void;
  onAttach: ((selection: Span) => void) | null;
  onHover: (second: number | null) => void;
};

export function Timeline(props: TimelineProps) {
  const { corpus, video, clip, span, second, selection, onSpan, onSeek, onSelect, onAttach, onHover } = props;
  const tracksRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<Drag | null>(null);
  const touchesRef = useRef(new Map<number, number>());
  const pinchRef = useRef<Pinch | null>(null);
  const spanRef = useRef(span);
  const [hover, setHover] = useState<Hover | null>(null);
  const [selecting, setSelecting] = useState(false);
  spanRef.current = span;

  const [from, to] = span;
  const scale = 100 / (to - from);
  const lanes = corpus.lanes(video);
  const isWhole = clip.start === 0 && clip.end === video.duration;

  useEffect(() => {
    const element = tracksRef.current;
    if (element === null) {
      return undefined;
    }
    const onWheel = (event: WheelEvent) => {
      const sideways = Math.abs(event.deltaX) > Math.abs(event.deltaY);
      if (!sideways && !event.ctrlKey && !event.metaKey) {
        return;
      }
      event.preventDefault();
      const rect = element.getBoundingClientRect();
      const [start, end] = spanRef.current;
      const length = end - start;
      if (sideways) {
        const shift = (event.deltaX / rect.width) * length;
        onSpan(fitSpan(start + shift, end + shift, video.duration));
        return;
      }
      const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
      const pivot = start + fraction * length;
      const wanted = Math.min(video.duration, Math.max(MIN_SPAN_SECONDS, length * Math.exp(event.deltaY * ZOOM_SENSITIVITY)));
      onSpan(fitSpan(pivot - fraction * wanted, pivot + (1 - fraction) * wanted, video.duration));
    };
    element.addEventListener("wheel", onWheel, { passive: false });
    return () => element.removeEventListener("wheel", onWheel);
  }, [onSpan, video.duration]);

  const locate = (clientX: number): Hover | null => {
    const element = tracksRef.current;
    if (element === null) {
      return null;
    }
    const rect = element.getBoundingClientRect();
    const x = Math.min(rect.width, Math.max(0, clientX - rect.left));
    const at = Math.floor(from + (x / rect.width) * (to - from));
    return { second: Math.min(video.duration - 1, Math.max(0, at)), x, width: rect.width };
  };

  const abandon = () => {
    const drag = dragRef.current;
    dragRef.current = null;
    setSelecting(false);
    setHover(null);
    onHover(null);
    if (drag !== null && drag.moved) {
      onSelect(drag.before);
    }
  };

  const zoom = (pinch: Pinch) => {
    const element = tracksRef.current;
    const now = spreadOf(touchesRef.current);
    if (element === null || now === null) {
      return;
    }
    const rect = element.getBoundingClientRect();
    const [start, end] = pinch.span;
    const length = end - start;
    const wanted = Math.min(video.duration, Math.max(MIN_SPAN_SECONDS, (length * pinch.distance) / now.distance));
    const pivot = start + ((pinch.middle - rect.left) / rect.width) * length;
    const fraction = Math.min(1, Math.max(0, (now.middle - rect.left) / rect.width));
    onSpan(fitSpan(pivot - fraction * wanted, pivot + (1 - fraction) * wanted, video.duration));
  };

  const release = (pointerId: number): boolean => {
    const touches = touchesRef.current;
    touches.delete(pointerId);
    if (pinchRef.current === null) {
      return false;
    }
    if (touches.size === 0) {
      pinchRef.current = null;
    }
    return true;
  };

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.pointerType === "touch") {
      const touches = touchesRef.current;
      if (event.isPrimary) {
        touches.clear();
        pinchRef.current = null;
      }
      touches.set(event.pointerId, event.clientX);
      const spread = touches.size === 2 ? spreadOf(touches) : null;
      if (spread !== null) {
        abandon();
        pinchRef.current = { ...spread, span: spanRef.current };
      }
    }
    const place = locate(event.clientX);
    if (event.button !== 0 || !event.isPrimary || place === null) {
      return;
    }
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = { anchor: place.second, x: event.clientX, moved: false, before: selection };
    if (event.pointerType !== "mouse") {
      setHover(place);
      onHover(place.second);
    }
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const touches = touchesRef.current;
    if (touches.has(event.pointerId)) {
      touches.set(event.pointerId, event.clientX);
    }
    if (pinchRef.current !== null) {
      zoom(pinchRef.current);
      return;
    }
    const place = locate(event.clientX);
    if (place === null) {
      return;
    }
    setHover(place);
    onHover(place.second);
    const drag = dragRef.current;
    if (drag === null) {
      return;
    }
    const slack = event.pointerType === "mouse" ? MOUSE_DRAG_PIXELS : TOUCH_DRAG_PIXELS;
    if (!drag.moved && Math.abs(event.clientX - drag.x) > slack) {
      drag.moved = true;
      setSelecting(true);
    }
    if (drag.moved) {
      onSelect([Math.min(drag.anchor, place.second), Math.max(drag.anchor, place.second) + 1]);
    }
  };

  const onPointerUp = (event: PointerEvent<HTMLDivElement>) => {
    if (release(event.pointerId)) {
      return;
    }
    const drag = dragRef.current;
    dragRef.current = null;
    setSelecting(false);
    if (event.pointerType !== "mouse") {
      setHover(null);
      onHover(null);
    }
    const place = locate(event.clientX);
    if (drag === null || place === null) {
      return;
    }
    if (drag.moved) {
      onSeek(Math.min(drag.anchor, place.second));
    } else {
      onSelect(null);
      onSeek(drag.anchor);
    }
  };

  const onPointerCancel = (event: PointerEvent<HTMLDivElement>) => {
    if (!release(event.pointerId)) {
      abandon();
    }
  };

  const onPointerLeave = () => {
    if (dragRef.current === null) {
      setHover(null);
      onHover(null);
    }
  };

  const onGripDrag = (event: DragEvent<HTMLDivElement>) => {
    if (selection === null) {
      return;
    }
    const range = { video_id: video.id, start: selection[0], end: selection[1] };
    writeClipDrag(event, { ...range, label: null }, corpus.label(range));
  };

  const step = timeStep(to - from, RULER_TICKS);
  const marks: number[] = [];
  for (let mark = Math.ceil(from / step) * step; mark < to; mark += step) {
    marks.push(mark);
  }
  const playheadVisible = second >= from && second < to;
  const selectionCentre = selection === null ? 0 : ((selection[0] + selection[1]) / 2 - from) * scale;
  const gripAt = Math.min(100, Math.max(0, selectionCentre));
  const gripStyle = { left: `${gripAt}%`, "--grip-shift": `${-gripAt}%` } as CSSProperties;

  return (
    <div className={lanes.length > ROOMY_LANES ? "timeline timeline-dense" : "timeline"}>
      <div className="timeline-rows">
        <div className="timeline-names">
          <span className="timeline-name">{corpus.phaseWord}</span>
          {lanes.map((lane) => (
            <span className="timeline-name" key={lane.instrument}>
              {lane.instrument}
            </span>
          ))}
        </div>
        <div
          className="timeline-tracks"
          ref={tracksRef}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerCancel}
          onPointerLeave={onPointerLeave}
        >
          <div className="track track-phase">
            {video.phases.map(([start, end, phase]) => (
              <Bar
                key={start}
                start={start}
                end={end}
                span={span}
                className="bar"
                color={corpus.phaseColors[phase]}
              />
            ))}
          </div>
          {lanes.map((lane) => (
            <div className="track" key={lane.instrument}>
              {lane.spans.map((laneSpan) => (
                <Bar
                  key={`${laneSpan.start}-${laneSpan.idle}`}
                  start={laneSpan.start}
                  end={laneSpan.end}
                  span={span}
                  className={laneSpan.idle ? "bar bar-idle" : "bar bar-active"}
                />
              ))}
            </div>
          ))}
          {!isWhole && <Bar start={0} end={clip.start} span={span} className="timeline-shade" />}
          {!isWhole && <Bar start={clip.end} end={video.duration} span={span} className="timeline-shade" />}
          {selection !== null && (
            <Bar start={selection[0]} end={selection[1]} span={span} className="timeline-selection" />
          )}
          {playheadVisible && <span className="timeline-playhead" style={{ left: `${(second + 0.5 - from) * scale}%` }} />}
          {hover !== null && <span className="timeline-hover" style={{ left: hover.x }} />}
          {hover !== null && (
            <div
              className="timeline-preview"
              style={{ left: Math.min(hover.width - PREVIEW_HALF_WIDTH, Math.max(PREVIEW_HALF_WIDTH, hover.x)) }}
            >
              <img src={thumbnailUrl(video.id, hover.second)} alt="" draggable={false} />
              <span>{formatTime(hover.second)}</span>
            </div>
          )}
          {selection !== null && !selecting && (
            <div
              className="timeline-grip"
              style={gripStyle}
              draggable
              onDragStart={onGripDrag}
              onPointerDown={(event) => event.stopPropagation()}
            >
              <span>
                {formatTime(selection[0])}–{formatTime(selection[1])}
              </span>
              {onAttach !== null && (
                <button type="button" aria-label="Add to chat" title="Add to chat" onClick={() => onAttach(selection)}>
                  <PlusIcon size={12} />
                </button>
              )}
            </div>
          )}
        </div>
        <div className="timeline-ruler">
          {marks.map((mark) => (
            <span key={mark} style={{ left: `${(mark - from) * scale}%` }}>
              {formatTime(mark)}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
