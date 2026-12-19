import { useEffect, useRef } from "react";

/** Tests shorten every polling interval (factor < 1); the app always uses 1. */
export const pollingConfig = { factor: 1 };

/**
 * Call `tick` every `intervalMs` while `active` is true (background jobs:
 * analysis, literature search, question generation, answer evaluation).
 * Stops when the component unmounts or `active` turns false; never runs two
 * ticks at once.
 */
export function usePolling(active: boolean, tick: () => Promise<unknown> | void, intervalMs = 2500): void {
  const tickRef = useRef(tick);
  tickRef.current = tick;
  useEffect(() => {
    if (!active) return undefined;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const loop = async () => {
      if (stopped) return;
      try {
        await tickRef.current();
      } finally {
        if (!stopped) timer = setTimeout(loop, intervalMs * pollingConfig.factor);
      }
    };
    timer = setTimeout(loop, intervalMs * pollingConfig.factor);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [active, intervalMs]);
}
