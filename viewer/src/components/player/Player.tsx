import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";

import type { Video } from "../../api/types";
import { rangeKey, type ClipRange } from "../../domain/clips";
import type { Corpus } from "../../domain/corpus";
import { formatTime } from "../../domain/time";
import {
  claimFocus,
  recallPosition,
  releaseFocus,
  rememberPosition,
  reportPlayhead,
  takePlayRequest,
  useFocus,
} from "../../state/focus";
import {
  PLAYBACK_RATES,
  report,
  selectCorpus,
  selectReadOnly,
  selectViewerHidden,
  setFullVideo,
  setPlaybackRate,
  useApp,
} from "../../state/store";
import { attachClip, hasClipAttachHandler } from "../../state/workspace";
import { NarrowIcon, PauseIcon, PlayIcon, RetryIcon, SpinnerIcon, WidenIcon } from "../icons";
import { fitSpan, Timeline, type Span } from "./Timeline";
import { SEEK_OFFSET_SECONDS, useStream } from "./useStream";

const HOLD_OFFSET_SECONDS = 0.5;
const CONTEXT_SHARE = 0.75;
const MIN_CONTEXT_SECONDS = 20;
const MAX_CONTEXT_SECONDS = 300;
const LONG_STEP_SECONDS = 10;
const LEAD_SHARE = 0.05;

function clipSpan(clip: ClipRange, duration: number): Span {
  if (clip.start === 0 && clip.end === duration) {
    return [0, duration];
  }
  const context = Math.min(
    MAX_CONTEXT_SECONDS,
    Math.max(MIN_CONTEXT_SECONDS, (clip.end - clip.start) * CONTEXT_SHARE),
  );
  return fitSpan(clip.start - context, clip.end + context, duration);
}

type PlayerProps = { tabKey: string; slot: string; clip: ClipRange; primary: boolean };

type ClipPlayerProps = PlayerProps & { corpus: Corpus; video: Video };

function ClipPlayer({ tabKey, slot, clip, primary, corpus, video }: ClipPlayerProps) {
  const owner = `${tabKey}:${slot}:${rangeKey(clip)}`;
  const lastSecond = video.duration - 1;
  const isWhole = clip.start === 0 && clip.end === video.duration;
  const videoRef = useRef<HTMLVideoElement>(null);
  const insideRef = useRef(false);
  const wantsPlayRef = useRef(false);
  const [initialSecond] = useState(() => {
    const remembered = recallPosition(owner);
    return remembered !== undefined && remembered <= lastSecond ? remembered : clip.start;
  });
  const [second, setSecond] = useState(initialSecond);
  const [playing, setPlaying] = useState(false);
  const [loading, setLoading] = useState(true);
  const [span, setSpan] = useState<Span>(() => clipSpan(clip, video.duration));
  const [selection, setSelection] = useState<Span | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);
  const rate = useApp((state) => state.playbackRate);
  const fullVideo = useApp((state) => state.fullVideo);
  const hidden = useApp(selectViewerHidden);
  const readOnly = useApp(selectReadOnly);
  const playRequest = useFocus((state) => state.playRequest);
  const { failed, ready, hasFull, retry, tune } = useStream(videoRef, clip.video_id, initialSecond);

  const seek = useCallback(
    (target: number) => {
      const element = videoRef.current;
      if (element === null) {
        return;
      }
      const wanted = Math.min(lastSecond, Math.max(0, Math.floor(target)));
      insideRef.current = false;
      element.currentTime = wanted + SEEK_OFFSET_SECONDS;
      setSecond(wanted);
    },
    [lastSecond],
  );

  const play = useCallback(
    (fromStart: boolean) => {
      const element = videoRef.current;
      if (element === null) {
        return;
      }
      const now = Math.floor(element.currentTime);
      if (fromStart || element.ended || now === clip.end - 1 || now >= lastSecond) {
        seek(clip.start);
      }
      element.play().catch((error: unknown) => {
        if (!(error instanceof DOMException && error.name === "AbortError")) {
          report(error);
        }
      });
    },
    [clip.start, clip.end, lastSecond, seek],
  );

  const toggle = useCallback(() => {
    const element = videoRef.current;
    if (element === null) {
      return;
    }
    wantsPlayRef.current = false;
    if (element.paused) {
      play(false);
    } else {
      element.pause();
    }
  }, [play]);

  const follow = useCallback(() => {
    const element = videoRef.current;
    if (element === null || element.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      return;
    }
    const time = element.currentTime;
    if (insideRef.current && !element.paused && time >= clip.end) {
      insideRef.current = false;
      element.pause();
      element.currentTime = clip.end - HOLD_OFFSET_SECONDS;
      setSecond(clip.end - 1);
    } else {
      insideRef.current = time >= clip.start && time < clip.end;
      setSecond(Math.min(lastSecond, Math.floor(time)));
    }
  }, [clip.start, clip.end, lastSecond]);

  useEffect(() => {
    const element = videoRef.current;
    if (element === null) {
      return undefined;
    }
    const onPlay = () => setPlaying(true);
    const onPause = () => setPlaying(false);
    const onBusy = () => setLoading(true);
    const onReady = () => setLoading(false);
    const onPlaying = () => {
      wantsPlayRef.current = false;
      setLoading(false);
    };
    const onSeeking = () => {
      insideRef.current = false;
      setLoading(true);
    };
    const listeners: [string, () => void][] = [
      ["play", onPlay],
      ["pause", onPause],
      ["ended", onPause],
      ["emptied", onPause],
      ["loadstart", onBusy],
      ["waiting", onBusy],
      ["seeking", onSeeking],
      ["canplay", onReady],
      ["playing", onPlaying],
      ["seeked", onReady],
      ["timeupdate", follow],
    ];
    for (const [name, listener] of listeners) {
      element.addEventListener(name, listener);
    }
    return () => {
      for (const [name, listener] of listeners) {
        element.removeEventListener(name, listener);
      }
    };
  }, [follow]);

  useEffect(() => {
    if (!playing) {
      return undefined;
    }
    let frame = 0;
    const step = () => {
      follow();
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [playing, follow]);

  useEffect(() => {
    setSpan((current) => {
      const [from, to] = current;
      if (second >= from && second < to) {
        return current;
      }
      const length = to - from;
      return fitSpan(second - length * LEAD_SHARE, second + length * (1 - LEAD_SHARE), video.duration);
    });
  }, [second, video.duration]);

  useEffect(() => {
    const element = videoRef.current;
    if (element !== null) {
      element.defaultPlaybackRate = rate;
      element.playbackRate = rate;
    }
    tune(rate, playing);
  }, [rate, playing, tune]);

  useEffect(() => {
    rememberPosition(owner, second);
    if (primary) {
      reportPlayhead(second);
    }
  }, [owner, primary, second]);

  const selectionStart = selection?.[0];
  const selectionEnd = selection?.[1];
  useEffect(() => {
    if (!primary) {
      return;
    }
    const base = { video_id: clip.video_id, start: clip.start, end: clip.end };
    const picked =
      selectionStart === undefined || selectionEnd === undefined
        ? null
        : { video_id: clip.video_id, start: selectionStart, end: selectionEnd };
    claimFocus({ owner, clip: base, selection: picked });
  }, [primary, owner, clip.video_id, clip.start, clip.end, selectionStart, selectionEnd]);

  useEffect(() => {
    if (!primary) {
      return undefined;
    }
    return () => releaseFocus(owner);
  }, [primary, owner]);

  useEffect(() => {
    if (primary && playRequest !== null && takePlayRequest(tabKey)) {
      wantsPlayRef.current = true;
    }
    if (wantsPlayRef.current && ready) {
      play(true);
    }
  }, [primary, playRequest, tabKey, play, ready]);

  useEffect(() => {
    if (hidden) {
      wantsPlayRef.current = false;
      videoRef.current?.pause();
    }
  }, [hidden]);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.shiftKey ? LONG_STEP_SECONDS : 1;
    if (event.key === " " && !(event.target instanceof HTMLButtonElement)) {
      event.preventDefault();
      toggle();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      seek(second - step);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      seek(second + step);
    } else if (event.key === "Escape") {
      setSelection(null);
    }
  };

  const cycleRate = () => {
    const next = PLAYBACK_RATES[(PLAYBACK_RATES.indexOf(rate) + 1) % PLAYBACK_RATES.length];
    setPlaybackRate(next ?? 1);
  };

  const showsWhole = span[0] === 0 && span[1] === video.duration;
  const shownSecond = hovered ?? second;
  const phase = corpus.phaseAt(video, shownSecond);
  const actions = corpus.actionsAt(video, shownSecond);
  const attach = ([start, end]: Span) => attachClip({ video_id: clip.video_id, start, end, label: null });

  return (
    <div className="player" tabIndex={0} onKeyDown={onKeyDown}>
      <div className="player-screen" onClick={toggle}>
        <video ref={videoRef} muted playsInline preload="auto" />
        {failed && (
          <button
            type="button"
            className="player-retry"
            aria-label="Retry"
            title="Retry"
            onClick={(event) => {
              event.stopPropagation();
              retry(second);
            }}
          >
            <RetryIcon size={18} />
          </button>
        )}
        {!failed && loading && (
          <span className="player-wait">
            <SpinnerIcon size={18} />
          </span>
        )}
      </div>
      <div className="player-controls">
        <button
          type="button"
          className="icon-button"
          aria-label={playing ? "Pause" : "Play"}
          title={playing ? "Pause" : "Play"}
          onClick={toggle}
        >
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
        <span className="player-time">
          {formatTime(second)}
          <span> / {formatTime(video.duration)}</span>
        </span>
        <span className="spacer" />
        {!isWhole && (
          <button
            type="button"
            className="icon-button"
            aria-label={showsWhole ? "Zoom to clip" : "Whole procedure"}
            title={showsWhole ? "Zoom to clip" : "Whole procedure"}
            onClick={() => setSpan(showsWhole ? clipSpan(clip, video.duration) : [0, video.duration])}
          >
            {showsWhole ? <NarrowIcon /> : <WidenIcon />}
          </button>
        )}
        {hasFull && (
          <button
            type="button"
            className="rate-button"
            aria-label="Quality"
            title="Quality"
            onClick={() => setFullVideo(!fullVideo)}
          >
            {fullVideo ? "Full" : "1 fps"}
          </button>
        )}
        <button type="button" className="rate-button" aria-label="Speed" title="Speed" onClick={cycleRate}>
          {rate}×
        </button>
      </div>
      <Timeline
        corpus={corpus}
        video={video}
        clip={clip}
        span={span}
        second={second}
        selection={selection}
        onSpan={setSpan}
        onSeek={seek}
        onSelect={setSelection}
        onHover={setHovered}
        onAttach={readOnly && !hasClipAttachHandler() ? null : attach}
      />
      <div className="player-readout">
        {phase !== null && (
          <span className="readout-phase">
            <i style={{ background: corpus.phaseColors[phase] }} />
            {corpus.phaseNames[phase]}
          </span>
        )}
        {actions.map((label) => (
          <span key={label}>{label}</span>
        ))}
      </div>
    </div>
  );
}

export function Player(props: PlayerProps) {
  const corpus = useApp(selectCorpus);
  const video = corpus?.video(props.clip.video_id);
  if (corpus === null || video === undefined) {
    return <div className="player-missing">{props.clip.video_id}</div>;
  }
  return <ClipPlayer {...props} corpus={corpus} video={video} />;
}
