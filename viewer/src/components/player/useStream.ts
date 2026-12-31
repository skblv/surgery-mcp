import Hls from "hls.js/light";
import { useCallback, useEffect, useRef, useState, type RefObject } from "react";

import { fullVideoUrl, hasFullVideo, playlistUrl } from "../../domain/clips";
import { useApp } from "../../state/store";

export const SEEK_OFFSET_SECONDS = 0.05;

const PAUSED_BUFFER_SECONDS = 12;
const BUFFER_SECONDS_PER_RATE = 15;
const MIN_PLAYING_BUFFER_SECONDS = 30;
const MAX_BUFFER_SECONDS = 240;
const BACK_BUFFER_SECONDS = 30;
const MAX_MEDIA_RECOVERIES = 2;
const NATIVE_HLS = "application/vnd.apple.mpegurl";

export type Stream = {
  failed: boolean;
  ready: boolean;
  hasFull: boolean;
  retry: (fromSecond: number) => void;
  tune: (rate: number, playing: boolean) => void;
};

export function useStream(
  videoRef: RefObject<HTMLVideoElement | null>,
  videoId: string,
  startSecond: number,
): Stream {
  const hlsRef = useRef<Hls | null>(null);
  const startRef = useRef(startSecond);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [hasFull, setHasFull] = useState<boolean | null>(null);
  const [unchecked, setUnchecked] = useState(false);
  const wantsFull = useApp((state) => state.fullVideo);
  const full = wantsFull ? hasFull : false;

  useEffect(() => {
    let current = true;
    setUnchecked(false);
    setHasFull(null);
    hasFullVideo(videoId).then(
      (found) => {
        if (current) {
          setHasFull(found);
        }
      },
      (error: unknown) => {
        console.error(error);
        if (current) {
          setUnchecked(true);
        }
      },
    );
    return () => {
      current = false;
    };
  }, [videoId, attempt]);

  useEffect(
    () =>
      useApp.subscribe((state, previous) => {
        const video = videoRef.current;
        if (state.fullVideo !== previous.fullVideo && video !== null && video.readyState > 0) {
          startRef.current = Math.floor(video.currentTime);
        }
      }),
    [videoRef],
  );

  useEffect(() => {
    const video = videoRef.current;
    if (video === null || full === null) {
      return undefined;
    }
    setFailed(false);
    const startPosition = startRef.current + SEEK_OFFSET_SECONDS;

    if (!full && Hls.isSupported()) {
      const hls = new Hls({
        enableWorker: false,
        startPosition,
        maxBufferSize: 0,
        maxBufferLength: PAUSED_BUFFER_SECONDS,
        maxMaxBufferLength: MAX_BUFFER_SECONDS,
        backBufferLength: BACK_BUFFER_SECONDS,
      });
      let mediaRecoveries = 0;
      hls.on(Hls.Events.ERROR, (_event, data) => {
        if (!data.fatal) {
          return;
        }
        if (data.type === Hls.ErrorTypes.MEDIA_ERROR && mediaRecoveries < MAX_MEDIA_RECOVERIES) {
          mediaRecoveries += 1;
          hls.recoverMediaError();
          return;
        }
        console.error(`Video ${videoId} could not be played: ${data.type} ${data.details}`);
        setFailed(true);
      });
      hls.loadSource(playlistUrl(videoId));
      hls.attachMedia(video);
      hlsRef.current = hls;
      return () => {
        hlsRef.current = null;
        hls.destroy();
      };
    }

    if (!full && video.canPlayType(NATIVE_HLS) === "") {
      console.error("This browser cannot play HLS video");
      setFailed(true);
      return undefined;
    }
    const seekToStart = () => {
      video.currentTime = startPosition;
    };
    const fail = () => {
      console.error(`Video ${videoId} could not be played`);
      setFailed(true);
    };
    video.addEventListener("loadedmetadata", seekToStart, { once: true });
    video.addEventListener("error", fail);
    video.preload = full ? "metadata" : "auto";
    video.src = full ? fullVideoUrl(videoId) : playlistUrl(videoId);
    return () => {
      video.removeEventListener("loadedmetadata", seekToStart);
      video.removeEventListener("error", fail);
      video.removeAttribute("src");
      video.load();
    };
  }, [videoRef, videoId, attempt, full]);

  const retry = useCallback((fromSecond: number) => {
    startRef.current = fromSecond;
    setAttempt((count) => count + 1);
  }, []);

  const tune = useCallback((rate: number, playing: boolean) => {
    const hls = hlsRef.current;
    if (hls === null) {
      return;
    }
    const wanted = Math.max(MIN_PLAYING_BUFFER_SECONDS, rate * BUFFER_SECONDS_PER_RATE);
    hls.config.maxBufferLength = playing ? Math.min(MAX_BUFFER_SECONDS, wanted) : PAUSED_BUFFER_SECONDS;
  }, []);

  return {
    failed: failed || (wantsFull && unchecked),
    ready: full !== null,
    hasFull: hasFull === true,
    retry,
    tune,
  };
}
