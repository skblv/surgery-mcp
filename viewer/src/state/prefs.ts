const PREFIX = "surgery-mcp.";
const memoryPrefs = new Map<string, string>();

function persistentStorage(): Storage | null {
  try {
    return typeof localStorage !== "undefined" ? localStorage : null;
  } catch (error) {
    if (error instanceof DOMException && error.name === "SecurityError") {
      return null;
    }
    throw error;
  }
}

export function readPref<Value>(name: string, accept: (value: unknown) => Value | undefined, fallback: Value): Value {
  const key = PREFIX + name;
  const store = persistentStorage();
  const raw = store !== null ? store.getItem(key) : (memoryPrefs.get(key) ?? null);
  if (raw === null) {
    return fallback;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (error) {
    if (!(error instanceof SyntaxError)) {
      throw error;
    }
    console.warn(`Discarding unreadable preference ${name}`);
    if (store !== null) {
      store.removeItem(key);
    } else {
      memoryPrefs.delete(key);
    }
    return fallback;
  }
  return accept(parsed) ?? fallback;
}

export function writePref(name: string, value: unknown): void {
  const key = PREFIX + name;
  const serialized = JSON.stringify(value);
  const store = persistentStorage();
  if (store !== null) {
    store.setItem(key, serialized);
  } else {
    memoryPrefs.set(key, serialized);
  }
}

export function acceptNumber(min: number, max: number): (value: unknown) => number | undefined {
  return (value) => (typeof value === "number" && value >= min && value <= max ? value : undefined);
}

export function acceptBoolean(value: unknown): boolean | undefined {
  return typeof value === "boolean" ? value : undefined;
}

export function acceptString(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}
