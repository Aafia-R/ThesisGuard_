// Reading a professor's question aloud with the BROWSER's own speech synthesis.
//
// Privacy rule: only voices with `localService === true` are ever used. Those
// run on the student's device. Other ("online") voices can send the text to the
// browser vendor's servers, so they are REFUSED: if no on-device English voice
// exists, this reports "unavailable" with a reason and never speaks. The voice
// is always set explicitly on each utterance, so the browser can never fall
// back to a default (possibly online) voice.
//
// Clarity (2026-11-29): natural pitch and a slightly slow rate for everyone (the
// professors differ by VOICE, not by distorted pitch); the best on-device voices
// first and novelty voices never; text cleaned for speech; and the question is
// spoken sentence by sentence, because some engines garble or cut off long
// utterances.
//
// The text to speak is the turn's stored prompt from the backend; nothing else.

import { useCallback, useEffect, useRef, useState } from "react";
import { PROFESSORS, professorOf } from "./professors";

export type BrowserSpeechStatus =
  | { kind: "checking" }
  | { kind: "available"; voices: number }
  | { kind: "unavailable"; reason: string };

export type SpeakOutcome = "playing" | "blocked";

const VOICE_WAIT_MS = 1500; // voices load asynchronously in some browsers
const START_GRACE_MS = 1000; // some engines never fire onstart: assume playing after this
const MAX_CHUNK = 180; // characters per utterance

export const NO_SYNTHESIS = "This browser cannot read questions aloud.";
export const ONLINE_ONLY =
  "This browser only offers online voices, which could send the question text to an outside service, so they are not used.";
export const NO_VOICES = "No on-device voice is installed in this browser.";

// Joke/effect voices shipped with some systems: hard to understand, never used.
const NOVELTY = /\b(albert|bad news|bahh|bells|boing|bubbles|cellos|good news|jester|organ|superstar|trinoids|whisper|wobble|zarvox|deranged|hysterical|pipe organ|fred|junior|ralph|grandma|grandpa|eddy|flo|reed|rocko|sandy|shelley)\b/i;
// Clear, natural-sounding on-device voices (Windows, macOS, iOS), preferred in this order of quality.
const PREFERRED = /\b(enhanced|premium|natural|neural|microsoft (aria|jenny|guy|zira|david|mark|hazel|george|susan|libby|ryan|sonia)|samantha|daniel|karen|moira|tessa|serena|kate|oliver|allison|ava|tom|susan|alex)\b/i;

function score(voice: SpeechSynthesisVoice): number {
  let value = 0;
  if (PREFERRED.test(voice.name)) value += 4;
  if (/\b(enhanced|premium|natural|neural)\b/i.test(voice.name)) value += 2;
  if (/^en[-_](us|gb)$/i.test(voice.lang)) value += 1;
  return value;
}

/** The usable on-device English voices, best first (novelty voices excluded). */
export function localEnglishVoices(voices: readonly SpeechSynthesisVoice[]): SpeechSynthesisVoice[] {
  return voices
    .filter((voice) => voice.localService === true && /^en([-_]|$)/i.test(voice.lang) && !NOVELTY.test(voice.name))
    .sort((a, b) => score(b) - score(a) || a.name.localeCompare(b.name));
}

/** A different on-device voice per professor where possible (from the best ones). */
export function voiceForProfessor(key: string, voices: readonly SpeechSynthesisVoice[]): SpeechSynthesisVoice | null {
  if (!voices.length) return null;
  const index = Math.max(0, PROFESSORS.findIndex((professor) => professor.key === key));
  return voices[index % voices.length];
}

/** Text a speech engine reads clearly: plain hyphens and spaces, no internal labels, common abbreviations spelled out. */
export function speakableText(text: string): string {
  return text
    .replace(/[‐‑‒]/g, "-")
    .replace(/[–—]/g, ", ")
    .replace(/[   ]/g, " ")
    .replace(/[‘’]/g, "'")
    .replace(/[“”]/g, '"')
    .replace(/\s*[([]\s*(?:see\s+)?[DW]\d{1,3}(?:\s*,?\s*p{1,2}\.?\s*\d+(?:\s*-\s*\d+)?)?(?:\s*[;,]\s*[DW]\d{1,3}(?:\s*,?\s*p{1,2}\.?\s*\d+)?)*\s*[)\]]/g, "")
    .replace(/\be\.g\./gi, "for example")
    .replace(/\bi\.e\./gi, "that is")
    .replace(/\bvs\.?(?=\s)/gi, "versus")
    .replace(/\betc\./gi, "and so on")
    .replace(/\s+([?.,;:!])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();
}

/** Sentences (and, if a sentence is very long, clauses) of at most MAX_CHUNK characters. */
export function speechChunks(text: string): string[] {
  const sentences = speakableText(text).match(/[^.?!]+[.?!]*["']?\s*/g) ?? [];
  const chunks: string[] = [];
  for (const raw of sentences) {
    let sentence = raw.trim();
    while (sentence.length > MAX_CHUNK) {
      const cut = Math.max(sentence.lastIndexOf(", ", MAX_CHUNK), sentence.lastIndexOf(" ", MAX_CHUNK));
      const at = cut > 40 ? cut + 1 : MAX_CHUNK;
      chunks.push(sentence.slice(0, at).trim());
      sentence = sentence.slice(at).trim();
    }
    if (sentence) chunks.push(sentence);
  }
  return chunks;
}

function statusFrom(all: readonly SpeechSynthesisVoice[]): BrowserSpeechStatus {
  const local = localEnglishVoices(all);
  if (local.length) return { kind: "available", voices: local.length };
  return { kind: "unavailable", reason: all.length ? ONLINE_ONLY : NO_VOICES };
}

export function useBrowserSpeech(onEnded: () => void) {
  const synth = typeof window !== "undefined" && "speechSynthesis" in window ? window.speechSynthesis : null;
  const [status, setStatus] = useState<BrowserSpeechStatus>(synth ? { kind: "checking" } : { kind: "unavailable", reason: NO_SYNTHESIS });
  const voices = useRef<SpeechSynthesisVoice[]>([]);
  const token = useRef(0); // events of a cancelled question are ignored
  const onEndedRef = useRef(onEnded);
  onEndedRef.current = onEnded;

  useEffect(() => {
    if (!synth) return;
    let settled = false;
    const refresh = () => {
      const all = synth.getVoices();
      voices.current = localEnglishVoices(all);
      if (all.length || settled) setStatus(statusFrom(all));
    };
    refresh();
    synth.addEventListener?.("voiceschanged", refresh);
    const timer = window.setTimeout(() => {
      settled = true;
      refresh();
    }, VOICE_WAIT_MS);
    return () => {
      window.clearTimeout(timer);
      synth.removeEventListener?.("voiceschanged", refresh);
      token.current += 1;
      synth.cancel();
    };
  }, [synth]);

  const stop = useCallback(() => {
    token.current += 1;
    synth?.cancel();
  }, [synth]);

  const speak = useCallback(
    (text: string, professorKey: string): Promise<SpeakOutcome> => {
      const voice = voiceForProfessor(professorKey, voices.current);
      if (!synth || !voice) return Promise.reject(new Error(NO_VOICES)); // never an online or default voice
      const chunks = speechChunks(text);
      if (!chunks.length) return Promise.reject(new Error("nothing to say"));
      stop();
      const mine = token.current;
      const rate = professorOf(professorKey)?.voice.rate ?? 0.95;
      return new Promise<SpeakOutcome>((resolve, reject) => {
        let started = false;
        const begin = () => {
          if (!started && token.current === mine) {
            started = true;
            resolve("playing");
          }
        };
        const sayChunk = (index: number) => {
          const utterance = new SpeechSynthesisUtterance(chunks[index]);
          utterance.voice = voice;
          utterance.lang = voice.lang;
          utterance.pitch = 1; // natural pitch: shifted pitch makes basic voices hard to understand
          utterance.rate = rate;
          utterance.onstart = begin;
          utterance.onend = () => {
            if (token.current !== mine) return;
            begin();
            if (index + 1 < chunks.length) sayChunk(index + 1);
            else onEndedRef.current();
          };
          utterance.onerror = (event) => {
            if (token.current !== mine || event.error === "interrupted" || event.error === "canceled") return;
            if (event.error === "not-allowed") resolve("blocked"); // needs a click first
            else reject(new Error(event.error || "speech failed"));
          };
          synth.speak(utterance);
        };
        sayChunk(0);
        window.setTimeout(begin, START_GRACE_MS);
      });
    },
    [synth, stop],
  );

  return { status, speak, stop };
}
