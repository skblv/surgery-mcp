export type Clip = {
  video_id: string;
  start: number;
  end: number;
  caption?: string | null;
  score?: number | null;
};

export type Attachment = {
  video_id: string;
  start: number;
  end: number;
  label?: string | null;
};

export type PlayerBlock = { type: "player"; clip: Clip };

export type ClipsBlock = { type: "clips"; reference: Clip | null; clips: Clip[] };

export type CompareBlock = { type: "compare"; clips: Clip[] };

export type ChartPoint = { x: string | number; y: number; clip: Clip | null };

export type ChartSeries = { name: string | null; points: ChartPoint[] };

export type ChartKind = "bar" | "line" | "scatter";

export type ChartBlock = {
  type: "chart";
  kind: ChartKind;
  x_label: string | null;
  y_label: string | null;
  series: ChartSeries[];
  highlight: string | null;
  stacked: boolean;
};

export type Prompt = { label: string; prompt: string; clip: Clip | null; hint?: string | null };

export type TableCell = string | number | Clip | Prompt | null;

export type TableBlock = { type: "table"; columns: string[]; rows: TableCell[][] };

export type Block = PlayerBlock | ClipsBlock | CompareBlock | ChartBlock | TableBlock;

export type NewView = { title: string; blocks: Block[] };

export type StoredView = NewView & { id: string; created_at: string; closed: boolean };

export type TextStep = { type: "text"; round: number; text: string };

export type ToolStatus = "running" | "done" | "error";

export type ToolStep = {
  type: "tool";
  round: number;
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  label: string;
  status: ToolStatus;
  summary: string | null;
  view_ids: string[];
};

export type Step = TextStep | ToolStep;

export type ViewerState = {
  title: string | null;
  clip: Attachment | null;
  playhead: number | null;
};

export type UserMessage = {
  role: "user";
  id: string;
  created_at: string;
  text: string;
  attachments: Attachment[];
  viewer: ViewerState | null;
};

export type TurnStatus = "running" | "complete" | "stopped" | "error";

export type AssistantMessage = {
  role: "assistant";
  id: string;
  created_at: string;
  model: string;
  effort: string | null;
  steps: Step[];
  status: TurnStatus;
  error: string | null;
};

export type Message = UserMessage | AssistantMessage;

export type Chat = {
  id: string;
  dataset: string;
  title: string;
  created_at: string;
  updated_at: string;
  model: string;
  effort: string | null;
  active_view_id: string | null;
  busy: boolean;
};

export type Share = { url: string; updated_at: string; title: string; last_message_id: string };

export type ChatData = { chat: Chat; messages: Message[]; views: StoredView[]; share?: Share | null };

export type ModelOption = {
  id: string;
  label: string;
  efforts: string[];
  default_effort: string | null;
};

export type Span = [start: number, end: number, id: number];

export type Video = {
  id: string;
  duration: number;
  phases: Span[];
  phase_spans: Span[];
  actions: Span[];
};

export type Vocabulary = {
  components: string[];
  names: Record<string, string[]>;
  phases: string[];
  actions: number[][];
};

export type Dataset = {
  id: string;
  title: string;
  phase_word: string;
  outside_phase: number | null;
  license?: string;
  license_url?: string;
  licensing_notice_url?: string;
  attribution?: string;
  source_url?: string;
  video_source_url?: string;
  vocabulary: Vocabulary;
  videos: Video[];
};

export type Bootstrap = {
  user: string;
  models: ModelOption[];
  default_model: string;
  datasets: Dataset[];
};

export type SharedChatData = ChatData &
  Pick<Bootstrap, "models" | "default_model"> & { dataset: Dataset; can_continue: boolean };

export type ChatCopy = { chat_id: string; url: string };

export type TurnRequest = {
  text: string;
  attachments: Attachment[];
  viewer: ViewerState | null;
  model: string;
  effort: string | null;
  regenerate: boolean;
};

export type TurnEvent =
  | { type: "start"; user_message: UserMessage; assistant_id: string }
  | { type: "text"; round: number; delta: string }
  | { type: "tool"; step: ToolStep }
  | { type: "view"; view: StoredView }
  | { type: "title"; title: string }
  | { type: "done"; message: AssistantMessage }
  | { type: "error"; message: string };
