import { memo, useMemo, useState, type DragEvent } from "react";

import type { Video } from "../../api/types";
import { writeClipDrag, type ClipRange } from "../../domain/clips";
import type { Corpus } from "../../domain/corpus";
import { formatDuration, formatTime } from "../../domain/time";
import { patchLayout, selectCorpus, useApp } from "../../state/store";
import { openClip } from "../../state/workspace";
import { ChevronIcon, PlusIcon, SearchIcon, SpinnerIcon } from "../icons";

type DragHandler = (event: DragEvent<HTMLElement>) => void;

export type DatasetOption = { id: string; title: string };

export type ExplorerProps = {
  datasets?: DatasetOption[];
  onSelectDataset?: (datasetId: string) => void;
  onSendClip?: (clip: ClipRange, label: string | null) => void;
  sendLabel?: string;
  loading?: boolean;
};

function show(clip: ClipRange, play: boolean): void {
  openClip(clip, { play });
  if (useApp.getState().compact) {
    patchLayout({ explorerOpen: false });
  }
}

function dragOf(corpus: Corpus, clip: ClipRange, label: string | null): DragHandler {
  return (event) => {
    event.stopPropagation();
    writeClipDrag(event, { ...clip, label }, corpus.label(clip));
  };
}

type VideoRowProps = {
  corpus: Corpus;
  video: Video;
  open: boolean;
  onToggle: (videoId: string) => void;
  onSendClip?: (clip: ClipRange, label: string | null) => void;
  sendLabel: string;
};

const VideoRow = memo(function VideoRow({ corpus, video, open, onToggle, onSendClip, sendLabel }: VideoRowProps) {
  const whole = { video_id: video.id, start: 0, end: video.duration };

  return (
    <li className="video">
      <div className="video-row" draggable onDragStart={dragOf(corpus, whole, null)}>
        <button
          type="button"
          className="video-toggle"
          aria-label={open ? "Collapse" : "Expand"}
          aria-expanded={open}
          onClick={() => onToggle(video.id)}
        >
          <ChevronIcon open={open} size={12} />
        </button>
        <button type="button" className="video-open" onClick={() => show(whole, false)}>
          <span className="video-id">{video.id}</span>
          <span className="video-strip">
            {video.phase_spans.map(([start, end, phase]) => (
              <i
                key={start}
                style={{
                  left: `${(start / video.duration) * 100}%`,
                  width: `${((end - start) / video.duration) * 100}%`,
                  background: corpus.phaseColors[phase],
                }}
              />
            ))}
          </span>
          <span className="video-length">{formatDuration(video.duration)}</span>
        </button>
        {onSendClip !== undefined && (
          <button
            type="button"
            className="video-send"
            aria-label={`${sendLabel} ${video.id}`}
            title={`${sendLabel} ${video.id}`}
            onClick={() => onSendClip(whole, null)}
          >
            <PlusIcon size={12} />
          </button>
        )}
      </div>
      {open && (
        <ol className="video-phases">
          {video.phase_spans.map(([start, end, phase]) => {
            const clip = { video_id: video.id, start, end };
            const name = corpus.phaseNames[phase] ?? null;
            return (
              <li key={start} className="video-phase-item" draggable onDragStart={dragOf(corpus, clip, name)}>
                <button type="button" className="video-phase" onClick={() => show(clip, true)}>
                  <i style={{ background: corpus.phaseColors[phase] }} />
                  <span className="video-phase-name">{name}</span>
                  <span className="video-phase-time">{formatTime(start)}</span>
                </button>
                {onSendClip !== undefined && (
                  <button
                    type="button"
                    className="video-send video-phase-send"
                    aria-label={`${sendLabel} ${video.id} ${name ?? formatTime(start)}`}
                    title={sendLabel}
                    onClick={() => onSendClip(clip, name)}
                  >
                    <PlusIcon size={11} />
                  </button>
                )}
              </li>
            );
          })}
        </ol>
      )}
    </li>
  );
});

function Procedures({ corpus, datasets, onSelectDataset, onSendClip, sendLabel, loading }: ExplorerProps & { corpus: Corpus; sendLabel: string }) {
  const [filter, setFilter] = useState("");
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(() => new Set());

  const videos = useMemo(() => {
    const tokens = filter.toLowerCase().split(/\s+/).filter(Boolean);
    return corpus.videos.filter((video) => tokens.every((token) => video.id.toLowerCase().includes(token)));
  }, [corpus, filter]);

  const toggle = useMemo(
    () => (videoId: string) => {
      setExpanded((current) => {
        const next = new Set(current);
        if (!next.delete(videoId)) {
          next.add(videoId);
        }
        return next;
      });
    },
    [],
  );

  return (
    <aside className="explorer">
      {datasets !== undefined && datasets.length > 1 && onSelectDataset !== undefined && (
        <div className="explorer-datasets" role="tablist" aria-label="Datasets">
          {datasets.map((option) => (
            <button
              key={option.id}
              type="button"
              role="tab"
              aria-selected={option.id === corpus.id}
              className={option.id === corpus.id ? "explorer-dataset explorer-dataset-on" : "explorer-dataset"}
              onClick={() => onSelectDataset(option.id)}
            >
              {option.title}
            </button>
          ))}
        </div>
      )}
      <header className="topbar">
        <label className="filter">
          {loading === true ? <SpinnerIcon size={13} /> : <SearchIcon size={13} />}
          <input
            type="search"
            placeholder={`${corpus.title} (${corpus.videos.length})`}
            aria-label="Filter procedures"
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
          />
        </label>
      </header>
      <ul className="videos">
        {videos.map((video) => (
          <VideoRow
            key={video.id}
            corpus={corpus}
            video={video}
            open={expanded.has(video.id)}
            onToggle={toggle}
            onSendClip={onSendClip}
            sendLabel={sendLabel}
          />
        ))}
      </ul>
    </aside>
  );
}

export function Explorer({ datasets, onSelectDataset, onSendClip, sendLabel = "Send to chat", loading }: ExplorerProps = {}) {
  const corpus = useApp(selectCorpus);
  if (corpus === null) {
    return null;
  }
  return (
    <Procedures
      key={corpus.id}
      corpus={corpus}
      datasets={datasets}
      onSelectDataset={onSelectDataset}
      onSendClip={onSendClip}
      sendLabel={sendLabel}
      loading={loading}
    />
  );
}
