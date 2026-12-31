import { memo, useEffect, useRef, type MouseEvent, type ReactNode } from "react";

import type { Block } from "../../api/types";
import { assertNever } from "../../domain/assert";
import { rangeKey } from "../../domain/clips";
import { showChat } from "../../state/panes";
import {
  patchLayout,
  selectCorpus,
  selectReadOnly,
  selectWorkspace,
  useApp,
  type Tab,
} from "../../state/store";
import { activateTab, closeTab } from "../../state/workspace";
import { BackIcon, CloseIcon, SidebarIcon } from "../icons";
import { Player } from "../player/Player";
import { ChartBlockView } from "./ChartBlock";
import { ClipsBlockView } from "./ClipsBlock";
import { CompareBlockView } from "./CompareBlock";
import { TableBlockView } from "./TableBlock";

const MIDDLE_BUTTON = 1;

type BlockViewProps = { tabKey: string; slot: string; block: Block; primary: boolean };

function BlockView({ tabKey, slot, block, primary }: BlockViewProps) {
  const corpus = useApp(selectCorpus);
  switch (block.type) {
    case "player": {
      const clip = corpus?.resolve(block.clip) ?? null;
      if (clip === null) {
        return <p className="block-missing">{block.clip.video_id}</p>;
      }
      return <Player key={rangeKey(clip)} tabKey={tabKey} slot={slot} clip={clip} primary={primary} />;
    }
    case "clips":
      return <ClipsBlockView tabKey={tabKey} slot={slot} block={block} primary={primary} />;
    case "compare":
      return <CompareBlockView block={block} />;
    case "chart":
      return <ChartBlockView block={block} />;
    case "table":
      return <TableBlockView block={block} />;
    default:
      return assertNever(block);
  }
}

const TabBlocks = memo(function TabBlocks({ tab }: { tab: Tab }) {
  const primaryIndex = tab.blocks.findIndex((block) => block.type === "player" || block.type === "clips");
  return (
    <div className="blocks">
      {tab.blocks.map((block, index) => (
        <BlockView key={index} tabKey={tab.key} slot={String(index)} block={block} primary={index === primaryIndex} />
      ))}
    </div>
  );
});

type TabButtonProps = { tab: Tab; active: boolean };

function TabButton({ tab, active }: TabButtonProps) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (active) {
      ref.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }, [active]);

  const onAuxClick = (event: MouseEvent<HTMLDivElement>) => {
    if (event.button === MIDDLE_BUTTON) {
      event.preventDefault();
      closeTab(tab.key);
    }
  };

  return (
    <div ref={ref} className={active ? "tab tab-on" : "tab"} onAuxClick={onAuxClick}>
      <button
        type="button"
        role="tab"
        aria-selected={active}
        className="tab-open"
        title={tab.title}
        onClick={() => activateTab(tab.key)}
      >
        {tab.title}
      </button>
      <button type="button" className="tab-close" aria-label="Close" title="Close" onClick={() => closeTab(tab.key)}>
        <CloseIcon size={11} />
      </button>
    </div>
  );
}

export function Viewer({ action }: { action?: ReactNode } = {}) {
  const tabs = useApp((state) => selectWorkspace(state).tabs);
  const activeKey = useApp((state) => selectWorkspace(state).activeKey);
  const explorerOpen = useApp((state) => state.layout.explorerOpen);
  const readOnly = useApp(selectReadOnly);
  const open = tabs.filter((tab) => !tab.closed);
  const active = open.find((tab) => tab.key === activeKey) ?? open.at(-1) ?? null;

  return (
    <section className="viewer">
      <header className="topbar topbar-tabs">
        <button type="button" className="icon-button pane-switch" aria-label="Chat" title="Chat" onClick={showChat}>
          <BackIcon />
        </button>
        <div className="tabs" role="tablist">
          {open.map((tab) => (
            <TabButton key={tab.key} tab={tab} active={tab.key === active?.key} />
          ))}
        </div>
        {action}
        {!readOnly && (
          <button
            type="button"
            className="icon-button"
            aria-label={explorerOpen ? "Hide procedures" : "Procedures"}
            title={explorerOpen ? "Hide procedures" : "Procedures"}
            onClick={() => patchLayout({ explorerOpen: !explorerOpen })}
          >
            <SidebarIcon side="right" />
          </button>
        )}
      </header>
      <div className="viewer-body">{active !== null && <TabBlocks key={active.key} tab={active} />}</div>
    </section>
  );
}
