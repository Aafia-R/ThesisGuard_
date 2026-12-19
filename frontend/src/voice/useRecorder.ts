// Microphone recording in the browser (MediaRecorder). The recording exists only
// in memory: it is handed to the caller as a Blob, sent once for transcription,
// and dropped. The microphone is released as soon as recording stops.

import { useCallback, useEffect, useRef, useState } from "react";

const CANDIDATE_TYPES = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4", "audio/webm"];

export class RecorderError extends Error {
  constructor(public reason: "unsupported" | "denied" | "no_device" | "failed") {
    super(reason);
  }
}

export function recorderSupported(): boolean {
  return typeof window !== "undefined" && "MediaRecorder" in window && !!navigator.mediaDevices?.getUserMedia;
}

function chooseType(): string | undefined {
  const Recorder = (window as unknown as { MediaRecorder: typeof MediaRecorder }).MediaRecorder;
  if (typeof Recorder?.isTypeSupported !== "function") return undefined;
  return CANDIDATE_TYPES.find((type) => Recorder.isTypeSupported(type));
}

export function useRecorder(maxSeconds: number, onLimit: () => void) {
  const [elapsed, setElapsed] = useState(0);
  const [level, setLevel] = useState(0);
  const recorder = useRef<MediaRecorder | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const chunks = useRef<Blob[]>([]);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const frame = useRef<number | null>(null);
  const audioContext = useRef<AudioContext | null>(null);
  const onLimitRef = useRef(onLimit);
  onLimitRef.current = onLimit;

  const release = useCallback(() => {
    if (timer.current) clearInterval(timer.current);
    if (frame.current !== null && typeof cancelAnimationFrame === "function") cancelAnimationFrame(frame.current);
    timer.current = null;
    frame.current = null;
    stream.current?.getTracks().forEach((track) => track.stop());
    stream.current = null;
    void audioContext.current?.close().catch(() => undefined);
    audioContext.current = null;
    setLevel(0);
  }, []);

  useEffect(() => () => {
    if (recorder.current && recorder.current.state !== "inactive") {
      recorder.current.ondataavailable = null;
      recorder.current.onstop = null;
      recorder.current.stop();
    }
    chunks.current = [];
    release();
  }, [release]);

  const start = useCallback(async () => {
    if (!recorderSupported()) throw new RecorderError("unsupported");
    let media: MediaStream;
    try {
      media = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (error) {
      const name = (error as DOMException)?.name;
      throw new RecorderError(name === "NotAllowedError" || name === "SecurityError" ? "denied" : name === "NotFoundError" ? "no_device" : "failed");
    }
    stream.current = media;
    chunks.current = [];
    const type = chooseType();
    let instance: MediaRecorder;
    try {
      instance = type ? new MediaRecorder(media, { mimeType: type }) : new MediaRecorder(media);
    } catch {
      release();
      throw new RecorderError("unsupported");
    }
    instance.ondataavailable = (event: BlobEvent) => {
      if (event.data && event.data.size > 0) chunks.current.push(event.data);
    };
    recorder.current = instance;
    instance.start(1000);
    const startedAt = Date.now();
    setElapsed(0);
    timer.current = setInterval(() => {
      const seconds = (Date.now() - startedAt) / 1000;
      setElapsed(seconds);
      if (seconds >= maxSeconds) onLimitRef.current();
    }, 250);
    // input level meter (optional: skipped where Web Audio is unavailable)
    const Context = (window as unknown as { AudioContext?: typeof AudioContext }).AudioContext;
    if (Context && typeof requestAnimationFrame === "function") {
      try {
        const context = new Context();
        const analyser = context.createAnalyser();
        analyser.fftSize = 512;
        context.createMediaStreamSource(media).connect(analyser);
        audioContext.current = context;
        const data = new Uint8Array(analyser.fftSize);
        const tick = () => {
          analyser.getByteTimeDomainData(data);
          let sum = 0;
          for (const value of data) sum += ((value - 128) / 128) ** 2;
          setLevel(Math.min(1, Math.sqrt(sum / data.length) * 3));
          frame.current = requestAnimationFrame(tick);
        };
        frame.current = requestAnimationFrame(tick);
      } catch {
        /* the meter is a nicety */
      }
    }
  }, [maxSeconds, release]);

  /** Stop and return the recording (in memory). */
  const stop = useCallback(
    () =>
      new Promise<Blob>((resolve, reject) => {
        const active = recorder.current;
        if (!active || active.state === "inactive") {
          release();
          reject(new RecorderError("failed"));
          return;
        }
        active.onstop = () => {
          const blob = new Blob(chunks.current, { type: active.mimeType || chooseType() || "audio/webm" });
          chunks.current = [];
          recorder.current = null;
          release();
          if (blob.size === 0) reject(new RecorderError("failed"));
          else resolve(blob);
        };
        active.stop();
      }),
    [release],
  );

  /** Stop and throw the recording away. */
  const cancel = useCallback(() => {
    const active = recorder.current;
    if (active && active.state !== "inactive") {
      active.ondataavailable = null;
      active.onstop = null;
      active.stop();
    }
    recorder.current = null;
    chunks.current = [];
    release();
    setElapsed(0);
  }, [release]);

  return { elapsed, level, start, stop, cancel };
}
