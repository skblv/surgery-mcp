const TICK_MULTIPLES = [1, 2, 2.5, 5, 10];
const TIME_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];
const COMPACT_THRESHOLD = 10_000;

export type Extent = { min: number; max: number };

export function niceStep(span: number, targetCount: number): number {
  if (span <= 0) {
    return 1;
  }
  const rough = span / Math.max(1, targetCount);
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const multiple = TICK_MULTIPLES.find((candidate) => candidate * magnitude >= rough) ?? 10;
  return multiple * magnitude;
}

export function niceExtent(values: number[], includeZero: boolean): Extent {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) {
    return { min: 0, max: 1 };
  }
  let min = Math.min(...finite);
  let max = Math.max(...finite);
  if (includeZero) {
    min = Math.min(0, min);
    max = Math.max(0, max);
  }
  if (min === max) {
    return { min: min - 1, max: max + 1 };
  }
  const step = niceStep(max - min, 5);
  return { min: Math.floor(min / step) * step, max: Math.ceil(max / step) * step };
}

export function ticks(extent: Extent, targetCount: number): number[] {
  const step = niceStep(extent.max - extent.min, targetCount);
  const first = Math.ceil(extent.min / step - 1e-9) * step;
  const values: number[] = [];
  for (let value = first; value <= extent.max + step * 1e-9; value += step) {
    values.push(Number(value.toPrecision(12)));
  }
  return values;
}

export function timeStep(span: number, targetCount: number): number {
  const rough = span / Math.max(1, targetCount);
  return TIME_STEPS.find((step) => step >= rough) ?? TIME_STEPS[TIME_STEPS.length - 1] ?? 3600;
}

export function formatNumber(value: number): string {
  if (!Number.isFinite(value)) {
    return "–";
  }
  if (Number.isInteger(value)) {
    return Math.abs(value) >= COMPACT_THRESHOLD ? value.toLocaleString("en-US") : String(value);
  }
  const magnitude = Math.abs(value);
  const digits = magnitude >= 100 ? 0 : magnitude >= 10 ? 1 : magnitude >= 1 ? 2 : 3;
  return value.toLocaleString("en-US", { maximumFractionDigits: digits });
}

export function seriesDecimalDigits(values: readonly number[]): number {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0 || finite.every(Number.isInteger)) {
    return 0;
  }
  const peak = Math.max(...finite.map(Math.abs));
  return peak >= 100 ? 0 : peak >= 10 ? 1 : peak >= 1 ? 2 : 3;
}

export function formatSeriesNumber(value: number, digits: number): string {
  if (!Number.isFinite(value)) {
    return "–";
  }
  if (digits === 0) {
    const rounded = Math.round(value);
    return Math.abs(rounded) >= COMPACT_THRESHOLD ? rounded.toLocaleString("en-US") : String(rounded);
  }
  return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
