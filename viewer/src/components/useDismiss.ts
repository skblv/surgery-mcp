import { useEffect, type RefObject } from "react";

export function useDismiss(ref: RefObject<HTMLElement | null>, active: boolean, dismiss: () => void): void {
  useEffect(() => {
    if (!active) {
      return undefined;
    }
    const onPointerDown = (event: PointerEvent) => {
      if (ref.current !== null && event.target instanceof Node && !ref.current.contains(event.target)) {
        dismiss();
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        dismiss();
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [ref, active, dismiss]);
}
