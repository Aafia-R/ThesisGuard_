// Playing a professor's question. The audio comes from the backend for a given
// turn (the backend reads the stored question); the browser never chooses the
// words. Object URLs are revoked as soon as they are no longer needed.

import { useCallback, useEffect, useRef } from "react";

export type PlayOutcome = "playing" | "blocked";

export function useSpeech(onEnded: () => void) {
  const audio = useRef<HTMLAudioElement | null>(null);
  const url = useRef<string | null>(null);
  const onEndedRef = useRef(onEnded);
  onEndedRef.current = onEnded;

  const stop = useCallback(() => {
    if (audio.current) {
      audio.current.onended = null;
      audio.current.pause();
      audio.current = null;
    }
    if (url.current) {
      URL.revokeObjectURL(url.current);
      url.current = null;
    }
  }, []);

  useEffect(() => stop, [stop]);

  const play = useCallback(
    async (clip: Blob): Promise<PlayOutcome> => {
      stop();
      url.current = URL.createObjectURL(clip);
      const element = new Audio(url.current);
      audio.current = element;
      element.onended = () => {
        stop();
        onEndedRef.current();
      };
      try {
        await element.play();
        return "playing";
      } catch (error) {
        if ((error as DOMException)?.name === "NotAllowedError") return "blocked"; // autoplay refused: ask for a click
        stop();
        throw error;
      }
    },
    [stop],
  );

  return { play, stop };
}
