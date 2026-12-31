import type { Dataset, Video } from "../api/types";
import type { ClipAddress, ClipRange } from "./clips";
import { formatTime } from "./time";

const INSTRUMENT = "instrument";
const VERB = "verb";
const IDLE_VERB = "null_verb";
const AUTOLAPARO_ID = "autolaparo";
const NO_TOOL_DETECTED = "no_tool_detected";
const NO_GESTURE_PREDICTED = "no_gesture_predicted";
const UNKNOWN_PHASE_COLOR = "#9a9a9a";
const OUTSIDE_COLOR = "#e0e0db";

const PHASE_COLORS: Record<string, string> = {
  preparation: "#a8a29e",
  calot_triangle_dissection: "#0f766e",
  clipping_and_cutting: "#d97706",
  gallbladder_dissection: "#3b6fd9",
  gallbladder_packaging: "#8b5cf6",
  cleaning_and_coagulation: "#d1495b",
  gallbladder_extraction: "#334155",
  nasal_corridor_creation: "#a8a29e",
  anterior_sphenoidotomy: "#0f766e",
  septum_displacement: "#d97706",
  sphenoid_sinus_clearance: "#3b6fd9",
  sellotomy: "#65a30d",
  durotomy: "#8b5cf6",
  tumour_excision: "#334155",
  haemostasis: "#d1495b",
  synthetic_graft_placement: "#0891b2",
  fat_graft_placement: "#eab308",
  gasket_seal_construct: "#c026d3",
  dural_sealant: "#92400e",
  nasal_packing: "#7dd3fc",
  debris_clearance: "#78716c",
  dividing_ligament_and_peritoneum: "#0f766e",
  dividing_uterine_vessels_and_ligament: "#d97706",
  transecting_vagina: "#3b6fd9",
  removing_specimen: "#8b5cf6",
  suturing_vagina: "#d1495b",
  washing: "#334155",
};

export type LaneSpan = { start: number; end: number; idle: boolean };

export type Lane = { instrument: string; spans: LaneSpan[] };

type Action = { label: string; instrument: number; instrumentRaw: string; verbRaw: string | null; idle: boolean };

export function readable(name: string): string {
  return name.replaceAll("_", " ");
}

function pick<Item>(items: readonly Item[] | undefined, index: number): Item {
  const item = items?.[index];
  if (item === undefined) {
    throw new Error(`Annotation index ${index} is outside the vocabulary`);
  }
  return item;
}

function mergeSpans(spans: LaneSpan[]): LaneSpan[] {
  const ordered = [...spans].sort((first, second) => first.start - second.start);
  const merged: LaneSpan[] = [];
  for (const span of ordered) {
    const last = merged.at(-1);
    if (last !== undefined && span.start <= last.end) {
      last.end = Math.max(last.end, span.end);
    } else {
      merged.push({ ...span });
    }
  }
  return merged;
}

export class Corpus {
  readonly id: string;
  readonly title: string;
  readonly phaseWord: string;
  readonly license: string | null;
  readonly licensingNoticeUrl: string | null;
  readonly videos: Video[];
  readonly phaseNames: string[];
  readonly phaseColors: string[];
  private readonly instruments: string[];
  private readonly actions: Action[];
  private readonly videoById: Map<string, Video>;
  private readonly lanesByVideo = new Map<string, Lane[]>();

  constructor(dataset: Dataset) {
    const { components, names, phases, actions } = dataset.vocabulary;
    const instrumentAt = components.indexOf(INSTRUMENT);
    const verbAt = components.indexOf(VERB);
    if (instrumentAt < 0) {
      throw new Error(`The actions of ${dataset.id} name no instrument`);
    }
    this.id = dataset.id;
    this.title = dataset.title;
    this.phaseWord = dataset.phase_word;
    this.license = dataset.license ?? null;
    this.licensingNoticeUrl = dataset.licensing_notice_url ?? null;
    this.videos = dataset.videos;
    this.videoById = new Map(dataset.videos.map((video) => [video.id, video]));
    this.phaseNames = phases.map(readable);
    this.phaseColors = phases.map((phase, index) =>
      index === dataset.outside_phase ? OUTSIDE_COLOR : (PHASE_COLORS[phase] ?? UNKNOWN_PHASE_COLOR),
    );
    this.instruments = (names[INSTRUMENT] ?? []).map(readable);
    this.actions = actions.map((ids) => {
      const parts = components.map((component, index) => pick(names[component], pick(ids, index)));
      const instrument = pick(ids, instrumentAt);
      const instrumentRaw = pick(parts, instrumentAt);
      const verbRaw = verbAt >= 0 ? (parts[verbAt] ?? null) : null;
      const idle = verbRaw === IDLE_VERB;
      const label = idle ? `${pick(this.instruments, instrument)} idle` : parts.map(readable).join(" ");
      return { label, instrument, instrumentRaw, verbRaw, idle };
    });
  }

  video(videoId: string): Video | undefined {
    return this.videoById.get(videoId);
  }

  resolve(address: ClipAddress): ClipRange | null {
    const video = this.videoById.get(address.video_id);
    if (video === undefined) {
      return null;
    }
    if (address.start === null || address.end === null) {
      return { video_id: video.id, start: 0, end: video.duration };
    }
    const start = Math.max(0, Math.floor(address.start));
    const end = Math.min(video.duration, Math.ceil(address.end));
    if (end <= start) {
      return null;
    }
    return { video_id: video.id, start, end };
  }

  isWhole(range: ClipRange): boolean {
    return range.start === 0 && range.end === this.videoById.get(range.video_id)?.duration;
  }

  label(range: ClipRange): string {
    if (this.isWhole(range)) {
      return range.video_id;
    }
    return `${range.video_id} ${formatTime(range.start)}–${formatTime(range.end)}`;
  }

  phaseAt(video: Video, second: number): number | null {
    for (const [start, end, phase] of video.phases) {
      if (second >= start && second < end) {
        return phase;
      }
    }
    return null;
  }

  actionsAt(video: Video, second: number): string[] {
    if (this.id === AUTOLAPARO_ID) {
      const tools: string[] = [];
      const gestures: string[] = [];
      for (const [start, end, actionId] of video.actions) {
        if (second >= start && second < end) {
          const action = pick(this.actions, actionId);
          if (action.instrumentRaw !== NO_TOOL_DETECTED) {
            const toolLabel = readable(action.instrumentRaw);
            if (!tools.includes(toolLabel)) {
              tools.push(toolLabel);
            }
          }
          if (action.verbRaw !== null && action.verbRaw !== NO_GESTURE_PREDICTED) {
            const gestureLabel = readable(action.verbRaw);
            if (!gestures.includes(gestureLabel)) {
              gestures.push(gestureLabel);
            }
          }
        }
      }
      const readout: string[] = [];
      if (tools.length > 0) {
        readout.push(`tools: ${tools.join(", ")}`);
      }
      if (gestures.length > 0) {
        readout.push(`gesture: ${gestures.join(", ")}`);
      }
      return readout;
    }
    const labels: string[] = [];
    for (const [start, end, action] of video.actions) {
      if (second >= start && second < end) {
        const { label } = pick(this.actions, action);
        if (!labels.includes(label)) {
          labels.push(label);
        }
      }
    }
    return labels;
  }

  lanes(video: Video): Lane[] {
    const cached = this.lanesByVideo.get(video.id);
    if (cached !== undefined) {
      return cached;
    }
    const groups = this.instruments.map(() => ({ active: [] as LaneSpan[], idle: [] as LaneSpan[] }));
    for (const [start, end, actionId] of video.actions) {
      const { instrument, idle } = pick(this.actions, actionId);
      const group = pick(groups, instrument);
      (idle ? group.idle : group.active).push({ start, end, idle });
    }
    const lanes = this.instruments.map((instrument, index) => {
      const group = pick(groups, index);
      return { instrument, spans: [...mergeSpans(group.idle), ...mergeSpans(group.active)] };
    });
    this.lanesByVideo.set(video.id, lanes);
    return lanes;
  }
}
