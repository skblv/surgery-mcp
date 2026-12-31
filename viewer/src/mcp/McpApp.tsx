import {
  App,
  applyHostFonts,
  applyHostStyleVariables,
  type McpUiHostContext,
} from "@modelcontextprotocol/ext-apps/app-with-deps";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { Attachment, Dataset, NewView } from "../api/types";
import { Explorer } from "../components/explorer/Explorer";
import { NarrowIcon, RetryIcon, SidebarIcon, SpinnerIcon, WidenIcon } from "../components/icons";
import { setPromptHandler } from "../components/viewer/TableBlock";
import { Viewer } from "../components/viewer/Viewer";
import { setMediaBase, type ClipRange } from "../domain/clips";
import { Corpus } from "../domain/corpus";
import { dismissNotice, notify, selectCorpus, useApp, type Tab } from "../state/store";
import { openClip, setClipAttachHandler } from "../state/workspace";
import {
  collectVideoIds,
  datasetTitle,
  formatClipForHost,
  formatPromptForHost,
  parseStandalonePayload,
  parseViewerPayload,
  type ViewerPayload,
} from "./blocks";

type DisplayMode = "inline" | "fullscreen" | "pip";

type Status =
  | { kind: "waiting" }
  | { kind: "loading" }
  | { kind: "empty" }
  | { kind: "ready" }
  | { kind: "error"; message: string };

const MCP_SHARED = { token: "mcp", canContinue: false };

function isStandaloneMode(): boolean {
  const { protocol, pathname, hash, search } = window.location;
  if (protocol !== "http:" && protocol !== "https:") {
    return false;
  }
  if (pathname === "/viewer" || pathname.endsWith("/viewer") || pathname.endsWith("/mcp-app.html")) {
    return true;
  }
  return hash.startsWith("#z=") || search.includes("dataset=") || window.parent === window;
}

function toTabs(views: NewView[]): Tab[] {
  const now = new Date().toISOString();
  return views.map((view, index) => ({
    ...view,
    key: `mcp-${index}-${Date.now()}`,
    id: `mcp-${index}`,
    created_at: now,
    closed: false,
  }));
}

function wholeVideoView(corpus: Corpus, videoId?: string): NewView | null {
  const video = videoId !== undefined ? corpus.video(videoId) : corpus.videos[0];
  if (video === undefined) {
    return null;
  }
  return {
    title: video.id,
    blocks: [{ type: "player", clip: { video_id: video.id, start: 0, end: video.duration, caption: null, score: null } }],
  };
}

function resolveDefaultViews(corpus: Corpus, requestedViews: NewView[]): NewView[] {
  if (requestedViews.length > 0) {
    return requestedViews.map((view) => ({
      ...view,
      blocks: view.blocks.map((block) => {
        if (block.type !== "player") {
          return block;
        }
        const video = corpus.video(block.clip.video_id);
        if (video !== undefined && block.clip.start === 0 && block.clip.end === 1 && video.duration > 1) {
          return { ...block, clip: { ...block.clip, end: video.duration } };
        }
        return block;
      }),
    }));
  }
  const fallback = wholeVideoView(corpus);
  return fallback !== null ? [fallback] : [];
}

async function copyText(text: string): Promise<boolean> {
  if (typeof navigator === "undefined" || navigator.clipboard === undefined) {
    return false;
  }
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export function McpApp() {
  const standalone = useMemo(() => isStandaloneMode(), []);
  const [status, setStatus] = useState<Status>({ kind: "waiting" });
  const [displayMode, setDisplayMode] = useState<DisplayMode>(standalone ? "fullscreen" : "inline");
  const [canFullscreen, setCanFullscreen] = useState(false);
  const [explorerOpen, setExplorerOpen] = useState(standalone);
  const [explorerLoading, setExplorerLoading] = useState(false);
  const [availableDatasets, setAvailableDatasets] = useState<string[]>([]);
  const notice = useApp((state) => state.notice);
  const activeDatasetId = useApp((state) => state.datasetId);
  const activeCorpus = useApp(selectCorpus);
  const appRef = useRef<App | null>(null);
  const originRef = useRef<string>("");
  const lastPayloadRef = useRef<ViewerPayload | null>(null);
  const fullCorporaRef = useRef<Map<string, Corpus>>(new Map());
  const requestIdRef = useRef(0);

  const fetchDataset = useCallback(async (origin: string, datasetId: string, videoIds: string[] | null): Promise<Corpus> => {
    if (videoIds === null) {
      const cached = fullCorporaRef.current.get(datasetId);
      if (cached !== undefined) {
        return cached;
      }
    }
    const suffix = videoIds === null ? "" : `?videos=${encodeURIComponent(videoIds.join(","))}`;
    const response = await fetch(`${origin}/public/datasets/${encodeURIComponent(datasetId)}${suffix}`);
    if (!response.ok) {
      throw new Error(`Could not load surgical timeline (${response.status})`);
    }
    const dataset = (await response.json()) as Dataset;
    const corpus = new Corpus(dataset);
    if (videoIds === null) {
      fullCorporaRef.current.set(datasetId, corpus);
    }
    return corpus;
  }, []);

  const upsertCorpusInStore = useCallback((corpus: Corpus) => {
    useApp.setState((state) => {
      const others = state.corpora.filter((item) => item.id !== corpus.id);
      return { corpora: [...others, corpus] };
    });
  }, []);

  const ensureFullDataset = useCallback(
    async (datasetId: string): Promise<Corpus> => {
      const origin = originRef.current;
      if (!origin) {
        throw new Error("Viewer origin is not initialized");
      }
      setExplorerLoading(true);
      try {
        const corpus = await fetchDataset(origin, datasetId, null);
        upsertCorpusInStore(corpus);
        return corpus;
      } finally {
        setExplorerLoading(false);
      }
    },
    [fetchDataset, upsertCorpusInStore],
  );

  const loadPayload = useCallback(
    async (payload: ViewerPayload) => {
      useApp.setState({ notice: null });
      lastPayloadRef.current = payload;
      originRef.current = payload.origin;
      setAvailableDatasets(payload.datasets);

      const wantExplorer = payload.explorer || payload.views.length === 0;
      const currentId = requestIdRef.current + 1;
      requestIdRef.current = currentId;
      setStatus({ kind: "loading" });

      try {
        setMediaBase(`${payload.origin}/public/media/`);
        const videoIds = wantExplorer ? null : collectVideoIds(payload.views);
        const corpus = await fetchDataset(payload.origin, payload.dataset, videoIds);
        if (requestIdRef.current !== currentId) {
          return;
        }
        const resolvedViews = resolveDefaultViews(corpus, payload.views);
        if (resolvedViews.length === 0 && !wantExplorer) {
          setStatus({ kind: "empty" });
          return;
        }
        const tabs = toTabs(resolvedViews);
        const cachedCorpora = [...fullCorporaRef.current.values()].filter((item) => item.id !== corpus.id);
        useApp.setState({
          stage: "shared",
          shared: MCP_SHARED,
          corpora: [...cachedCorpora, corpus],
          datasetId: corpus.id,
          selectedId: null,
          drafts: { [corpus.id]: { tabs, activeKey: tabs[0]?.key ?? null } },
          compact: false,
          pane: "viewer",
        });
        setExplorerOpen(wantExplorer);
        setStatus({ kind: "ready" });
      } catch (error: unknown) {
        if (requestIdRef.current !== currentId) {
          return;
        }
        const message = error instanceof Error ? error.message : "Could not load viewer data";
        setStatus({ kind: "error", message });
      }
    },
    [fetchDataset],
  );

  const dispatchClipToChat = useCallback(
    async (clip: ClipRange, label: string | null) => {
      const state = useApp.getState();
      const corpus = selectCorpus(state);
      const datasetId = corpus?.id ?? state.datasetId;
      const video = corpus?.video(clip.video_id);
      const message = formatClipForHost(datasetId, clip, label, video?.duration);
      const shortLabel = corpus !== null ? corpus.label(clip) : `${clip.video_id}`;
      const app = appRef.current;

      if (!standalone && app !== null) {
        try {
          if (typeof app.updateModelContext === "function") {
            void app
              .updateModelContext({
                content: [{ type: "text", text: message }],
              })
              .catch(() => {});
          }
          const reply = await app.sendMessage({
            role: "user",
            content: [{ type: "text", text: message }],
          });
          if (reply?.isError !== true) {
            notify(`Sent ${shortLabel} to chat`);
            return;
          }
        } catch {
          // Fall through to clipboard copy when the host declines ui/message.
        }
      }

      const copied = await copyText(message);
      const displayFallback = formatClipForHost(datasetTitle(datasetId), clip, label, video?.duration);
      notify(copied ? `Copied ${shortLabel} — paste into chat` : displayFallback);
    },
    [standalone],
  );

  const handleToggleExplorer = useCallback(() => {
    setExplorerOpen((current) => {
      const next = !current;
      if (next) {
        const datasetId = useApp.getState().datasetId;
        if (datasetId && !fullCorporaRef.current.has(datasetId)) {
          void ensureFullDataset(datasetId).catch((error: unknown) => {
            notify(error instanceof Error ? error.message : "Could not load procedures");
          });
        }
      }
      return next;
    });
  }, [ensureFullDataset]);

  const handleSelectDataset = useCallback(
    (nextDatasetId: string) => {
      if (nextDatasetId === useApp.getState().datasetId && fullCorporaRef.current.has(nextDatasetId)) {
        return;
      }
      void ensureFullDataset(nextDatasetId)
        .then((corpus) => {
          const currentDraft = useApp.getState().drafts[corpus.id];
          const hasTabs = currentDraft !== undefined && currentDraft.tabs.some((tab) => !tab.closed);
          useApp.setState((state) => ({
            datasetId: corpus.id,
            drafts: hasTabs
              ? state.drafts
              : { ...state.drafts, [corpus.id]: { tabs: [], activeKey: null } },
          }));
          if (!hasTabs && corpus.videos[0] !== undefined) {
            const first = corpus.videos[0];
            openClip({ video_id: first.id, start: 0, end: first.duration }, { play: false });
          }
        })
        .catch((error: unknown) => {
          notify(error instanceof Error ? error.message : "Could not switch dataset");
        });
    },
    [ensureFullDataset],
  );

  useEffect(() => {
    setClipAttachHandler((clip: Attachment) => {
      void dispatchClipToChat(clip, clip.label ?? null);
    });
    return () => {
      setClipAttachHandler(null);
    };
  }, [dispatchClipToChat]);

  useEffect(() => {
    if (standalone) {
      setPromptHandler((prompt) => {
        const formatted = formatPromptForHost(prompt);
        void copyText(formatted).then((copied) => {
          notify(copied ? "Copied prompt — paste into chat" : formatted);
        });
      });
      const loadFromLocation = () => {
        const isLocalBridgeRoot =
          (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1") &&
          window.location.pathname === "/" &&
          window.location.hash === "" &&
          window.location.search === "";
        if (isLocalBridgeRoot) {
          setStatus({ kind: "loading" });
          return;
        }
        void parseStandalonePayload(window.location.origin, window.location.hash, window.location.search)
          .then((payload) => loadPayload(payload))
          .catch((error: unknown) => {
            setStatus({
              kind: "error",
              message: error instanceof Error ? error.message : "Could not read viewer link",
            });
          });
      };
      loadFromLocation();
      window.addEventListener("hashchange", loadFromLocation);
      return () => {
        window.removeEventListener("hashchange", loadFromLocation);
        setPromptHandler(null);
      };
    }

    const app = new App({ name: "Surgical Video MCP Viewer", version: "0.1.0" }, {}, { autoResize: true });
    appRef.current = app;

    const syncContext = (context: McpUiHostContext) => {
      if (context.displayMode !== undefined) {
        setDisplayMode(context.displayMode);
      }
      if (context.availableDisplayModes !== undefined) {
        setCanFullscreen(context.availableDisplayModes.includes("fullscreen"));
      }
      if (context.styles?.variables !== undefined) {
        applyHostStyleVariables(context.styles.variables);
      }
      if (context.styles?.css?.fonts !== undefined) {
        applyHostFonts(context.styles.css.fonts);
      }
      if (context.safeAreaInsets !== undefined) {
        const { top, right, bottom, left } = context.safeAreaInsets;
        document.body.style.padding = `${top}px ${right}px ${bottom}px ${left}px`;
      }
    };

    app.ontoolinput = () => {
      setStatus((current) => (current.kind === "ready" ? current : { kind: "loading" }));
    };

    app.ontoolresult = (result) => {
      const payload = parseViewerPayload(result);
      if (payload === null) {
        if (lastPayloadRef.current === null) {
          setStatus({ kind: "empty" });
        }
        return;
      }
      void loadPayload(payload);
    };

    app.onhostcontextchanged = syncContext;
    app.onteardown = async () => ({});

    setPromptHandler((prompt) => {
      const formatted = formatPromptForHost(prompt);
      void app
        .sendMessage({
          role: "user",
          content: [{ type: "text", text: formatted }],
        })
        .catch(() => copyText(formatted).then((ok) => notify(ok ? "Copied prompt — paste into chat" : formatted)));
    });

    void app.connect().then(() => {
      const context = app.getHostContext();
      if (context !== undefined) {
        syncContext(context);
      }
    });

    return () => {
      setPromptHandler(null);
      appRef.current = null;
    };
  }, [loadPayload, standalone]);

  const toggleFullscreen = () => {
    const app = appRef.current;
    if (app === null) {
      return;
    }
    const next: DisplayMode = displayMode === "fullscreen" ? "inline" : "fullscreen";
    void app.requestDisplayMode({ mode: next }).then((reply) => {
      setDisplayMode(reply.mode);
    });
  };

  if (status.kind === "waiting" || status.kind === "loading") {
    return (
      <div className="mcp-status">
        <SpinnerIcon size={15} />
        <span>Loading surgical viewer…</span>
      </div>
    );
  }

  if (status.kind === "empty") {
    return (
      <div className="mcp-status">
        <span>No visual tab opened for this call.</span>
      </div>
    );
  }

  if (status.kind === "error") {
    return (
      <div className="mcp-status mcp-status-error">
        <span>{status.message}</span>
        {lastPayloadRef.current !== null && (
          <button
            type="button"
            className="icon-button"
            aria-label="Retry"
            title="Retry"
            onClick={() => {
              if (lastPayloadRef.current !== null) {
                void loadPayload(lastPayloadRef.current);
              }
            }}
          >
            <RetryIcon size={14} />
          </button>
        )}
      </div>
    );
  }

  const datasetOptions = (availableDatasets.length > 0 ? availableDatasets : [activeDatasetId]).map((id) => ({
    id,
    title: datasetTitle(id),
  }));

  const licenseLabel = activeCorpus?.license ?? null;
  const licenseUrl = activeCorpus?.licensingNoticeUrl ?? null;

  const headerActions = (
    <>
      {licenseUrl !== null && (
        <a
          className="mcp-license-link"
          href={licenseUrl}
          target="_blank"
          rel="noopener noreferrer"
          title={licenseLabel ? `Data license (${licenseLabel})` : "Data license and attributions"}
          onClick={(event) => {
            const app = appRef.current;
            if (!standalone && app !== null) {
              event.preventDefault();
              void app.openLink({ url: licenseUrl }).catch(() => {
                window.open(licenseUrl, "_blank", "noopener,noreferrer");
              });
            }
          }}
        >
          {licenseLabel !== null && <span className="mcp-license-code">{licenseLabel} · </span>}
          <span>Data license</span>
        </a>
      )}
      {!standalone && canFullscreen && (
        <button
          type="button"
          className="icon-button"
          aria-label={displayMode === "fullscreen" ? "Exit fullscreen" : "Fullscreen"}
          title={displayMode === "fullscreen" ? "Exit fullscreen" : "Fullscreen"}
          onClick={toggleFullscreen}
        >
          {displayMode === "fullscreen" ? <NarrowIcon /> : <WidenIcon />}
        </button>
      )}
      <button
        type="button"
        className={explorerOpen ? "icon-button mcp-explorer-toggle is-on" : "icon-button mcp-explorer-toggle"}
        aria-label={explorerOpen ? "Hide video explorer" : "Browse all videos"}
        aria-pressed={explorerOpen}
        title={explorerOpen ? "Hide video explorer" : "Browse all videos"}
        onClick={handleToggleExplorer}
      >
        <SidebarIcon side="right" />
      </button>
    </>
  );

  const shellClass = [
    "mcp-shell",
    standalone || displayMode === "fullscreen" ? "mcp-shell-fullscreen" : "",
    explorerOpen ? "mcp-shell-explorer" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className={shellClass}>
      <div className="mcp-workspace">
        <Viewer action={headerActions} />
        {explorerOpen && (
          <Explorer
            datasets={datasetOptions}
            onSelectDataset={handleSelectDataset}
            onSendClip={(clip, label) => {
              void dispatchClipToChat(clip, label);
            }}
            sendLabel={standalone ? "Copy clip for chat" : "Send to chat"}
            loading={explorerLoading}
          />
        )}
      </div>
      {notice !== null && (
        <div className="toast" role="status">
          <span>{notice.text}</span>
          <button type="button" className="icon-button" onClick={() => dismissNotice(notice.id)}>
            ×
          </button>
        </div>
      )}
    </div>
  );
}
