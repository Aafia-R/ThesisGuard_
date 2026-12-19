import { useEffect, useState } from "react";
import { api } from "../api/endpoints";

let cached: boolean | null = null;

/** True when the server runs the keyless demo (AI_DEFAULT_MODEL=demo/...). Asked once per page load. */
export function useDemoMode(): boolean {
  const [demo, setDemo] = useState<boolean>(cached ?? false);
  useEffect(() => {
    if (cached !== null) return;
    let alive = true;
    api
      .health()
      .then((health) => {
        cached = Boolean(health.demo_mode);
        if (alive) setDemo(cached);
      })
      .catch(() => {
        /* no banner if the status is unknown */
      });
    return () => {
      alive = false;
    };
  }, []);
  return demo;
}
