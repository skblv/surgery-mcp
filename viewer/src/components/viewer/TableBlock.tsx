import { useMemo, useState } from "react";

import type { Clip, Prompt, TableBlock, TableCell } from "../../api/types";
import { readable } from "../../domain/corpus";
import { formatNumber } from "../../domain/scale";
import { showChat } from "../../state/panes";
import {
  focusComposer,
  patchComposer,
  selectCorpus,
  selectReadOnly,
  selectWorkspaceKey,
  useApp,
} from "../../state/store";
import { ClipChip } from "../ClipChip";
import { ArrowDownIcon, ArrowUpIcon } from "../icons";

type Sort = { column: number; descending: boolean };

function isPrompt(cell: TableCell): cell is Prompt {
  return typeof cell === "object" && cell !== null && "prompt" in cell;
}

function isClip(cell: TableCell): cell is Clip {
  return typeof cell === "object" && cell !== null && "video_id" in cell;
}

function sortValue(cell: TableCell): string | number | null {
  if (isPrompt(cell)) {
    return cell.label;
  }
  if (isClip(cell)) {
    return `${cell.video_id} ${String(cell.start).padStart(6, "0")}`;
  }
  return cell;
}

let promptHandler: ((prompt: Prompt) => void) | null = null;

export function setPromptHandler(handler: ((prompt: Prompt) => void) | null): void {
  promptHandler = handler;
}

function draft(prompt: Prompt): void {
  if (promptHandler !== null) {
    promptHandler(prompt);
    return;
  }
  const state = useApp.getState();
  const clip = prompt.clip === null ? null : (selectCorpus(state)?.resolve(prompt.clip) ?? null);
  const attachments = clip === null ? [] : [{ ...clip, label: null }];
  patchComposer(selectWorkspaceKey(state), { text: prompt.prompt, attachments });
  focusComposer();
  showChat();
}

function compareCells(first: TableCell, second: TableCell): number {
  const left = sortValue(first);
  const right = sortValue(second);
  if (left === null || right === null) {
    return left === right ? 0 : left === null ? 1 : -1;
  }
  if (typeof left === "number" && typeof right === "number") {
    return left - right;
  }
  return String(left).localeCompare(String(right), "en-US", { numeric: true });
}

function CellView({ cell }: { cell: TableCell }) {
  const corpus = useApp(selectCorpus);
  const readOnly = useApp(selectReadOnly);
  if (cell === null) {
    return null;
  }
  if (typeof cell === "number") {
    return <>{formatNumber(cell)}</>;
  }
  if (typeof cell === "string") {
    return <>{cell}</>;
  }
  if (isPrompt(cell)) {
    if (readOnly && promptHandler === null) {
      return <span title={cell.hint ?? undefined}>{cell.label}</span>;
    }
    return (
      <button type="button" className="cell-prompt" title={cell.hint ?? "Ask"} onClick={() => draft(cell)}>
        {cell.label}
      </button>
    );
  }
  const clip = corpus?.resolve(cell) ?? null;
  if (clip === null) {
    return <>{cell.video_id}</>;
  }
  const caption = cell.caption ?? null;
  return (
    <ClipChip clip={clip} label={caption} tone="link">
      {caption}
    </ClipChip>
  );
}

export function TableBlockView({ block }: { block: TableBlock }) {
  const [sort, setSort] = useState<Sort | null>(null);

  const numeric = useMemo(
    () =>
      block.columns.map((_, column) =>
        block.rows.every((row) => {
          const cell = row[column] ?? null;
          return cell === null || typeof cell === "number";
        }),
      ),
    [block],
  );

  const rows = useMemo(() => {
    const indexed = block.rows.map((cells, index) => ({ cells, index }));
    if (sort === null) {
      return indexed;
    }
    const direction = sort.descending ? -1 : 1;
    return indexed.sort((first, second) => {
      const left = first.cells[sort.column] ?? null;
      const right = second.cells[sort.column] ?? null;
      if (left === null || right === null) {
        return compareCells(left, right);
      }
      return direction * compareCells(left, right) || first.index - second.index;
    });
  }, [block, sort]);

  const toggle = (column: number) => {
    setSort((current) => {
      if (current === null || current.column !== column) {
        return { column, descending: numeric[column] === true };
      }
      return current.descending === (numeric[column] === true) ? { column, descending: !current.descending } : null;
    });
  };

  return (
    <div className="table-frame">
      <table className="table">
        <thead>
          <tr>
            {block.columns.map((name, column) => (
              <th key={column} className={numeric[column] ? "cell-number" : undefined}>
                <button type="button" onClick={() => toggle(column)}>
                  <span>{readable(name)}</span>
                  {sort?.column === column &&
                    (sort.descending ? <ArrowDownIcon size={11} /> : <ArrowUpIcon size={11} />)}
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(({ cells, index }) => (
            <tr key={index}>
              {block.columns.map((_, column) => {
                const cell = cells[column] ?? null;
                return (
                  <td key={column} className={typeof cell === "number" ? "cell-number" : undefined}>
                    <CellView cell={cell} />
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
