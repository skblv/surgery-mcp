import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { CompareBlock } from "../../api/types";
import type { ClipRange } from "../../domain/clips";
import { formatTime } from "../../domain/time";
import {
  PLAYBACK_RATES,
  report,
  selectCorpus,
  selectViewerHidden,
  setFullVideo,
  setPlaybackRate,
  useApp,
} from "../../state/store";
import { ClipChip } from "../ClipChip";
import { PauseIcon, PlayIcon, RestartIcon, RetryIcon } from "../icons";
import { SEEK_OFFSET_SECONDS, useStream, type Stream } from "../player/useStream";

const HOLD_OFFSET_SECONDS = 0.5;

type Item = { clip: ClipRange; caption: string | null };

type Cell = { element: HTMLVideoElement; tune: Stream["tune"] };

type CompareCellProps = { item: Item; index: number; register: (index: number, cell: Cell | null) => void };

function CompareCell({ item, index, register }: CompareCellProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const { failed, retry, tune } = useStream(videoRef, item.clip.video_id, item.clip.start);

  useEffect(() => {
    const element = videoRef.current;
    if (element === null) {
      return undefined;
    }
    register(index, { element, tune });
    return () => register(index, null);
  }, [index, register, tune]);

  return (
    <figure className="compare-cell">
      <div className="player-screen">
        <video ref={videoRef} muted playsInline preload="auto" />
        {failed && (
          <button
            type="button"
            className="player-retry"
            aria-label="Retry"
            title="Retry"
            onClick={() => retry(item.clip.start)}
          >
            <RetryIcon size={18} />
          </button>
        )}
      </div>
      <figcaption>
        <ClipChip clip={item.clip} tone="link" />
        {item.caption !== null && <span>{item.caption}</span>}
      </figcaption>
    </figure>
  );
}

export function CompareBlockView({ block }: { block: CompareBlock }) {
  const corpus = useApp(selectCorpus);
  const rate = useApp((state) => state.playbackRate);
  const fullVideo = useApp((state) => state.fullVideo);
  const hidden = useApp(selectViewerHidden);
  const cellsRef = useRef(new Map<number, Cell>());
  const [playing, setPlaying] = useState(false);
  const [offset, setOffset] = useState(0);

  const items = useMemo(() => {
    const resolved: Item[] = [];
    for (const clip of block.clips) {
      const range = corpus?.resolve(clip) ?? null;
      if (range !== null) {
        resolved.push({ clip: range, caption: clip.caption ?? null });
      }
    }
    return resolved;
  }, [block, corpus]);
  const longest = Math.max(1, ...items.map(({ clip }) => clip.end - clip.start));

  const register = useCallback((index: number, cell: Cell | null) => {
    if (cell === null) {
      cellsRef.current.delete(index);
    } else {
      cellsRef.current.set(index, cell);
    }
  }, []);

  const eachCell = useCallback(
    (visit: (cell: Cell, clip: ClipRange) => void) => {
      items.forEach(({ clip }, index) => {
        const cell = cellsRef.current.get(index);
        if (cell !== undefined) {
          visit(cell, clip);
        }
      });
    },
    [items],
  );

  const seekAll = (target: number) => {
    eachCell(({ element }, clip) => {
      element.currentTime = clip.start + Math.min(target, clip.end - clip.start - 1) + SEEK_OFFSET_SECONDS;
    });
    setOffset(target);
  };

  const playAll = () => {
    if (offset >= longest - 1) {
      seekAll(0);
    }
    eachCell(({ element }, clip) => {
      if (element.currentTime < clip.end - 1) {
        element.play().catch((error: unknown) => {
          if (!(error instanceof DOMException && error.name === "AbortError")) {
            report(error);
          }
        });
      }
    });
    setPlaying(true);
  };

  const pauseAll = () => {
    eachCell(({ element }) => element.pause());
    setPlaying(false);
  };

  useEffect(() => {
    if (hidden) {
      eachCell(({ element }) => element.pause());
      setPlaying(false);
    }
  }, [hidden, eachCell]);

  useEffect(() => {
    if (!playing) {
      return undefined;
    }
    let frame = 0;
    const step = () => {
      let furthest = 0;
      let active = false;
      eachCell(({ element }, clip) => {
        if (!element.paused && element.currentTime >= clip.end) {
          element.pause();
          element.currentTime = clip.end - HOLD_OFFSET_SECONDS;
        }
        active = active || !element.paused;
        const position = Math.floor(element.currentTime - clip.start);
        furthest = Math.max(furthest, Math.min(clip.end - clip.start - 1, position));
      });
      setOffset(Math.max(0, furthest));
      if (active) {
        frame = requestAnimationFrame(step);
      } else {
        setPlaying(false);
      }
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [playing, eachCell]);

  useEffect(() => {
    eachCell(({ element, tune }) => {
      element.defaultPlaybackRate = rate;
      element.playbackRate = rate;
      tune(rate, playing);
    });
  }, [rate, playing, eachCell]);

  const cycleRate = () => {
    const next = PLAYBACK_RATES[(PLAYBACK_RATES.indexOf(rate) + 1) % PLAYBACK_RATES.length];
    setPlaybackRate(next ?? 1);
  };

  const switchQuality = () => {
    pauseAll();
    setFullVideo(!fullVideo);
  };

  return (
    <section className="compare">
      <div className="compare-grid">
        {items.map((item, index) => (
          <CompareCell key={index} item={item} index={index} register={register} />
        ))}
      </div>
      <div className="player-controls">
        <button
          type="button"
          className="icon-button"
          aria-label={playing ? "Pause" : "Play"}
          title={playing ? "Pause" : "Play"}
          onClick={playing ? pauseAll : playAll}
        >
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
        <button type="button" className="icon-button" aria-label="Restart" title="Restart" onClick={() => seekAll(0)}>
          <RestartIcon />
        </button>
        <span className="player-time">
          {formatTime(offset)}
          <span> / {formatTime(longest)}</span>
        </span>
        <input
          type="range"
          className="scrubber"
          aria-label="Position"
          min={0}
          max={longest - 1}
          value={offset}
          onChange={(event) => seekAll(Number(event.target.value))}
        />
        <button type="button" className="rate-button" aria-label="Quality" title="Quality" onClick={switchQuality}>
          {fullVideo ? "Full" : "1 fps"}
        </button>
        <button type="button" className="rate-button" aria-label="Speed" title="Speed" onClick={cycleRate}>
          {rate}×
        </button>
      </div>
    </section>
  );
}
