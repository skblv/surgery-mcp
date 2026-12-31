const COMPACT_SCREEN = "(max-width: 900px), (pointer: coarse) and (max-height: 500px)";
const COARSE_POINTER = "(pointer: coarse)";
const REDUCED_MOTION = "(prefers-reduced-motion: reduce)";
const KEYBOARD_MIN_PIXELS = 100;
const CRAMPED_BELOW_PIXELS = 260;
const CRAMPED = "cramped";
const ZOOM_TOLERANCE = 0.01;

export function isCompact(): boolean {
  return window.matchMedia(COMPACT_SCREEN).matches;
}

export function isTouch(): boolean {
  return window.matchMedia(COARSE_POINTER).matches;
}

export function scrolling(): ScrollBehavior {
  return window.matchMedia(REDUCED_MOTION).matches ? "auto" : "smooth";
}

export function hideKeyboardIfCramped(): void {
  const focused = document.activeElement;
  if (document.documentElement.classList.contains(CRAMPED) && focused instanceof HTMLElement) {
    focused.blur();
  }
}

export function watchCompact(listener: (compact: boolean) => void): void {
  window.matchMedia(COMPACT_SCREEN).addEventListener("change", (event) => listener(event.matches));
}

export function watchKeyboard(): void {
  const viewport = window.visualViewport;
  if (viewport === null) {
    return;
  }
  const root = document.documentElement;
  const sync = () => {
    if (Math.abs(viewport.scale - 1) > ZOOM_TOLERANCE) {
      return;
    }
    const covered = root.clientHeight - viewport.height > KEYBOARD_MIN_PIXELS;
    root.classList.toggle(CRAMPED, covered && viewport.height < CRAMPED_BELOW_PIXELS);
    if (covered) {
      root.style.setProperty("--app-height", `${viewport.height}px`);
      root.style.setProperty("--app-top", `${viewport.pageTop}px`);
    } else {
      root.style.removeProperty("--app-height");
      root.style.removeProperty("--app-top");
    }
  };
  viewport.addEventListener("resize", sync);
  viewport.addEventListener("scroll", sync);
}
