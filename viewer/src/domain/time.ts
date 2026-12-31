const SECONDS_PER_MINUTE = 60;
const SECONDS_PER_HOUR = 3600;
const MAX_TIME_PARTS = 3;
const DIGITS = /^\d+$/;

export function formatTime(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(whole / SECONDS_PER_HOUR);
  const minutes = Math.floor((whole % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE);
  const padded = String(whole % SECONDS_PER_MINUTE).padStart(2, "0");
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, "0")}:${padded}`;
  }
  return `${minutes}:${padded}`;
}

export function formatDuration(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds));
  if (whole < SECONDS_PER_MINUTE) {
    return `${whole}s`;
  }
  return formatTime(whole);
}

export function parseTime(text: string): number | null {
  const parts = text.trim().split(":");
  if (parts.length > MAX_TIME_PARTS || !parts.every((part) => DIGITS.test(part))) {
    return null;
  }
  const values = parts.map(Number);
  if (values.slice(1).some((value) => value >= SECONDS_PER_MINUTE)) {
    return null;
  }
  return values.reduce((total, value) => total * SECONDS_PER_MINUTE + value, 0);
}
