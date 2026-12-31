import { useCallback, useLayoutEffect, useMemo, useRef, useState, type PointerEvent } from "react";

import type { ChartBlock, ChartPoint, ChartSeries } from "../../api/types";
import { assertNever } from "../../domain/assert";
import { readable, type Corpus } from "../../domain/corpus";
import { formatNumber, formatSeriesNumber, niceExtent, seriesDecimalDigits, ticks } from "../../domain/scale";
import { selectCorpus, useApp } from "../../state/store";
import { openClip } from "../../state/workspace";
import { useDismiss } from "../useDismiss";

const SERIES_COLORS = [
  "#2a2a2a",
  "#0f766e",
  "#d97706",
  "#3b6fd9",
  "#8b5cf6",
  "#d1495b",
  "#a8a29e",
  "#0891b2",
  "#65a30d",
  "#be185d",
];
const MUTED_COLOR = "#c9c9c5";
const MARK_COLOR = "#0f766e";
const PLOT_HEIGHT = 280;
const MARGIN = { top: 14, right: 16, bottom: 28, left: 48 };
const HOVER_REACH_PIXELS = 28;
const X_LABEL_PIXELS = 72;
const Y_TICKS = 5;
const X_TICKS = 6;

type Painted = { name: string | null; color: string };

function paint(series: ChartSeries[], corpus: Corpus | null): Painted[] {
  const names = series.map((entry) => (entry.name === null ? null : readable(entry.name)));
  const phases = names.map((name) =>
    name === null || corpus === null ? -1 : corpus.phaseNames.indexOf(name.toLowerCase()),
  );
  const allPhases = phases.every((phase) => phase >= 0);
  return names.map((name, index) => {
    const phaseColor = allPhases ? corpus?.phaseColors[phases[index] ?? -1] : undefined;
    return { name, color: phaseColor ?? SERIES_COLORS[index % SERIES_COLORS.length] ?? MARK_COLOR };
  });
}

function openPoint(point: ChartPoint): void {
  const corpus = selectCorpus(useApp.getState());
  const clip = point.clip === null ? null : (corpus?.resolve(point.clip) ?? null);
  if (clip !== null) {
    openClip(clip, { play: true });
  }
}

function Legend({ painted }: { painted: Painted[] }) {
  if (painted.length < 2 || painted.every((entry) => entry.name === null)) {
    return null;
  }
  return (
    <ul className="chart-legend">
      {painted.map((entry, index) => (
        <li key={index}>
          <i style={{ background: entry.color }} />
          {entry.name}
        </li>
      ))}
    </ul>
  );
}

type BarRow = { label: string; points: (ChartPoint | null)[] };

function barRows(series: ChartSeries[]): BarRow[] {
  const rowByLabel = new Map<string, BarRow>();
  series.forEach((entry, seriesIndex) => {
    for (const point of entry.points) {
      const label = String(point.x);
      let row = rowByLabel.get(label);
      if (row === undefined) {
        row = { label, points: series.map(() => null) };
        rowByLabel.set(label, row);
      }
      row.points[seriesIndex] = point;
    }
  });
  return [...rowByLabel.values()];
}

type ChartProps = { block: ChartBlock; painted: Painted[] };

type Part = { series: number; point: ChartPoint; from: number };

function StackedLine({
  row,
  painted,
  scale,
  digits,
}: {
  row: BarRow;
  painted: Painted[];
  scale: number;
  digits: number;
}) {
  const parts: Part[] = [];
  let total = 0;
  row.points.forEach((point, series) => {
    if (point !== null && point.y > 0) {
      parts.push({ series, point, from: total });
      total += point.y;
    }
  });

  return (
    <span className="bars-line">
      <span className="bars-track">
        {parts.map(({ series, point, from }) => {
          const entry = painted[series];
          const title = `${entry?.name ?? ""} ${formatSeriesNumber(point.y, digits)}`.trim();
          const style = { left: `${from * scale}%`, width: `${point.y * scale}%`, background: entry?.color };
          if (point.clip === null) {
            return <i key={series} className="bars-part" style={style} title={title} />;
          }
          return (
            <button
              key={series}
              type="button"
              className="bars-part"
              style={style}
              title={title}
              aria-label={title}
              onClick={() => openPoint(point)}
            />
          );
        })}
      </span>
      <span className="bars-value">{formatSeriesNumber(total, digits)}</span>
    </span>
  );
}

function BarChart({ block, painted }: ChartProps) {
  const rows = useMemo(() => barRows(block.series), [block.series]);
  const values = rows.flatMap((row) => row.points.flatMap((point) => (point === null ? [] : [point.y])));
  const single = block.series.length === 1;
  const stacked = block.stacked && !single && values.every((value) => value >= 0);
  const totals = rows.map((row) => row.points.reduce((sum, point) => sum + (point?.y ?? 0), 0));
  const plottedValues = stacked ? totals : values;
  const digits = seriesDecimalDigits(plottedValues);
  const extent = niceExtent(plottedValues, true);
  const scale = 100 / (extent.max - extent.min);
  const zero = (0 - extent.min) * scale;

  return (
    <figure className="chart">
      <Legend painted={painted} />
      {(block.x_label !== null || block.y_label !== null) && (
        <figcaption className="bars-head">
          <span>{block.x_label}</span>
          <span>{block.y_label}</span>
        </figcaption>
      )}
      <ol className="bars">
        {rows.map((row) => {
          const marked = block.highlight !== null && row.label === block.highlight;
          return (
            <li key={row.label} className={marked ? "bars-row bars-row-marked" : "bars-row"}>
              <span className="bars-label" title={readable(row.label)}>
                {readable(row.label)}
              </span>
              <span className="bars-stack">
                {stacked && <StackedLine row={row} painted={painted} scale={scale} digits={digits} />}
                {!stacked &&
                  row.points.map((point, index) => {
                    if (point === null) {
                      return null;
                    }
                    const end = (point.y - extent.min) * scale;
                    const idle = block.highlight !== null && single ? MUTED_COLOR : painted[index]?.color;
                    const style = {
                      left: `${Math.min(zero, end)}%`,
                      width: `${Math.abs(end - zero)}%`,
                      background: marked && single ? MARK_COLOR : idle,
                    };
                    const line = (
                      <>
                        <span className="bars-track">
                          <i className="bars-part" style={style} />
                        </span>
                        <span className="bars-value">{formatSeriesNumber(point.y, digits)}</span>
                      </>
                    );
                    if (point.clip === null) {
                      return (
                        <span key={index} className="bars-line">
                          {line}
                        </span>
                      );
                    }
                    return (
                      <button key={index} type="button" className="bars-line" onClick={() => openPoint(point)}>
                        {line}
                      </button>
                    );
                  })}
              </span>
            </li>
          );
        })}
      </ol>
    </figure>
  );
}

type Dot = { series: number; point: ChartPoint; x: number; y: number; marked: boolean };

function PlotChart({ block, painted }: ChartProps) {
  const corpus = useApp(selectCorpus);
  const frameRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [hover, setHover] = useState<Dot | null>(null);
  const [pinned, setPinned] = useState(false);
  const freshRef = useRef(false);

  const unpin = useCallback(() => {
    setHover(null);
    setPinned(false);
  }, []);
  useDismiss(frameRef, pinned, unpin);

  useLayoutEffect(() => {
    const frame = frameRef.current;
    if (frame === null) {
      return undefined;
    }
    const observer = new ResizeObserver(() => setWidth(frame.clientWidth));
    observer.observe(frame);
    setWidth(frame.clientWidth);
    return () => observer.disconnect();
  }, []);

  const layout = useMemo(() => {
    const points = block.series.flatMap((entry) => entry.points);
    const numeric = points.every((point) => typeof point.x === "number");
    const categories = numeric ? [] : [...new Set(points.map((point) => String(point.x)))];
    const position = (point: ChartPoint) => (numeric ? Number(point.x) : categories.indexOf(String(point.x)));
    const xExtent = numeric
      ? niceExtent(points.map(position), false)
      : { min: -0.5, max: Math.max(0.5, categories.length - 0.5) };
    const yExtent = niceExtent(
      points.map((point) => point.y),
      false,
    );
    const innerWidth = Math.max(1, width - MARGIN.left - MARGIN.right);
    const innerHeight = PLOT_HEIGHT - MARGIN.top - MARGIN.bottom;
    const toX = (value: number) => MARGIN.left + ((value - xExtent.min) / (xExtent.max - xExtent.min)) * innerWidth;
    const toY = (value: number) => MARGIN.top + (1 - (value - yExtent.min) / (yExtent.max - yExtent.min)) * innerHeight;
    const dots: Dot[][] = block.series.map((entry, series) =>
      entry.points.map((point) => ({
        series,
        point,
        x: toX(position(point)),
        y: toY(point.y),
        marked: block.highlight !== null && String(point.x) === block.highlight,
      })),
    );
    const every = Math.max(1, Math.ceil(categories.length / Math.max(1, Math.floor(innerWidth / X_LABEL_PIXELS))));
    const xMarks = numeric
      ? ticks(xExtent, X_TICKS).map((value) => ({ x: toX(value), text: formatNumber(value) }))
      : categories.flatMap((category, index) =>
          index % every === 0 ? [{ x: toX(index), text: readable(category) }] : [],
        );
    const yMarks = ticks(yExtent, Y_TICKS).map((value) => ({ y: toY(value), text: formatNumber(value) }));
    return { dots, xMarks, yMarks, innerWidth };
  }, [block, width]);

  const nearestDot = (event: PointerEvent<SVGSVGElement>): Dot | null => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    let nearest: Dot | null = null;
    let reach = HOVER_REACH_PIXELS;
    for (const dot of layout.dots.flat()) {
      const distance = Math.hypot(dot.x - x, dot.y - y);
      if (distance < reach) {
        reach = distance;
        nearest = dot;
      }
    }
    return nearest;
  };

  const onPointerMove = (event: PointerEvent<SVGSVGElement>) => {
    if (event.pointerType === "mouse") {
      setHover(nearestDot(event));
    }
  };

  const onPointerLeave = (event: PointerEvent<SVGSVGElement>) => {
    if (event.pointerType === "mouse") {
      setHover(null);
    }
  };

  const onPointerDown = (event: PointerEvent<SVGSVGElement>) => {
    if (event.pointerType === "mouse") {
      return;
    }
    const dot = nearestDot(event);
    freshRef.current = dot !== hover;
    setHover(dot);
    setPinned(dot !== null);
  };

  const onPointerCancel = () => {
    if (freshRef.current) {
      freshRef.current = false;
      unpin();
    }
  };

  const onClick = () => {
    if (hover !== null && !freshRef.current) {
      openPoint(hover.point);
    }
    freshRef.current = false;
  };

  const hoveredClip = hover === null || hover.point.clip === null ? null : (corpus?.resolve(hover.point.clip) ?? null);
  const hoveredSeries = hover === null ? null : (painted[hover.series]?.name ?? null);

  return (
    <figure className="chart">
      <Legend painted={painted} />
      {block.y_label !== null && <figcaption className="chart-caption">{block.y_label}</figcaption>}
      <div className="plot" ref={frameRef}>
        {width > 0 && (
          <svg
            width={width}
            height={PLOT_HEIGHT}
            className={hoveredClip === null ? undefined : "plot-clickable"}
            onPointerMove={onPointerMove}
            onPointerLeave={onPointerLeave}
            onPointerDown={onPointerDown}
            onPointerCancel={onPointerCancel}
            onClick={onClick}
          >
            {layout.yMarks.map((mark) => (
              <g key={mark.y}>
                <line className="plot-grid" x1={MARGIN.left} x2={width - MARGIN.right} y1={mark.y} y2={mark.y} />
                <text className="plot-tick" x={MARGIN.left - 8} y={mark.y} textAnchor="end" dominantBaseline="middle">
                  {mark.text}
                </text>
              </g>
            ))}
            {layout.xMarks.map((mark) => (
              <text
                key={`${mark.x}:${mark.text}`}
                className="plot-tick"
                x={mark.x}
                y={PLOT_HEIGHT - MARGIN.bottom + 16}
                textAnchor="middle"
              >
                {mark.text}
              </text>
            ))}
            {block.kind === "line" &&
              layout.dots.map((dots, index) => (
                <polyline
                  key={index}
                  className="plot-line"
                  stroke={painted[index]?.color}
                  points={dots.map((dot) => `${dot.x},${dot.y}`).join(" ")}
                />
              ))}
            {layout.dots.flat().map((dot, index) => (
              <circle
                key={index}
                cx={dot.x}
                cy={dot.y}
                r={dot === hover || dot.marked ? 4.5 : block.kind === "line" ? 2.5 : 3.5}
                fill={dot.marked ? MARK_COLOR : painted[dot.series]?.color}
                className={dot.marked ? "plot-dot plot-dot-marked" : "plot-dot"}
              />
            ))}
          </svg>
        )}
        {hover !== null && (
          <div
            className="plot-tip"
            style={{ left: Math.min(Math.max(hover.x, 70), Math.max(70, width - 70)), top: hover.y }}
          >
            {hoveredSeries !== null && <span>{hoveredSeries}</span>}
            <span>
              {typeof hover.point.x === "number" ? formatNumber(hover.point.x) : readable(hover.point.x)}
              {" · "}
              <b>{formatNumber(hover.point.y)}</b>
            </span>
            {hoveredClip !== null && <span>{hover.point.clip?.caption ?? corpus?.label(hoveredClip)}</span>}
          </div>
        )}
      </div>
      {block.x_label !== null && <figcaption className="chart-caption chart-caption-x">{block.x_label}</figcaption>}
    </figure>
  );
}

export function ChartBlockView({ block }: { block: ChartBlock }) {
  const corpus = useApp(selectCorpus);
  const painted = useMemo(() => paint(block.series, corpus), [block.series, corpus]);
  switch (block.kind) {
    case "bar":
      return <BarChart block={block} painted={painted} />;
    case "line":
    case "scatter":
      return <PlotChart block={block} painted={painted} />;
    default:
      return assertNever(block.kind);
  }
}
