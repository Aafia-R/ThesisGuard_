// The voice side of one viva turn, as a small pure state machine.
//
//   idle ──SPEAK_REQUEST──▶ loading_question ──SPEAK_PLAYING──▶ speaking ──SPEAK_DONE──▶ idle
//                                  │ SPEAK_BLOCKED (autoplay refused) ▶ needs_gesture
//   idle ──MIC_REQUEST──▶ requesting_mic ──RECORD_STARTED──▶ recording ──RECORD_STOPPED──▶ transcribing
//   transcribing ──TRANSCRIBED──▶ idle   (the transcript is put in the answer box for review)
//   any failure ──▶ error (with what can be retried); RESET on a new turn; DISMISS clears an error.
//
// Submitting and assessment are NOT here: they stay on the existing answer path.

export type VoicePhase =
  | { kind: "idle" }
  | { kind: "loading_question" }
  | { kind: "speaking" }
  | { kind: "needs_gesture" }
  | { kind: "requesting_mic" }
  | { kind: "recording" }
  | { kind: "transcribing" }
  | { kind: "error"; message: string; retry: "speak" | "transcribe" | null };

export type VoiceEvent =
  | { type: "SPEAK_REQUEST" }
  | { type: "SPEAK_PLAYING" }
  | { type: "SPEAK_BLOCKED" }
  | { type: "SPEAK_DONE" }
  | { type: "SPEAK_ERROR"; message: string }
  | { type: "MIC_REQUEST" }
  | { type: "MIC_DENIED"; message: string }
  | { type: "RECORD_STARTED" }
  | { type: "RECORD_STOPPED" }
  | { type: "RECORD_CANCEL" }
  | { type: "TRANSCRIBED" }
  | { type: "TRANSCRIBE_ERROR"; message: string }
  | { type: "RETRY_TRANSCRIBE" }
  | { type: "DISMISS" }
  | { type: "RESET" };

export const IDLE: VoicePhase = { kind: "idle" };

const BUSY = new Set(["requesting_mic", "recording", "transcribing"]);

export function voiceReducer(state: VoicePhase, event: VoiceEvent): VoicePhase {
  switch (event.type) {
    case "RESET":
      return IDLE;
    case "DISMISS":
      return state.kind === "error" ? IDLE : state;
    case "SPEAK_REQUEST":
      // never talk over the student or a transcription in progress
      return BUSY.has(state.kind) ? state : { kind: "loading_question" };
    case "SPEAK_PLAYING":
      return state.kind === "loading_question" ? { kind: "speaking" } : state;
    case "SPEAK_BLOCKED":
      return state.kind === "loading_question" ? { kind: "needs_gesture" } : state;
    case "SPEAK_DONE":
      return state.kind === "speaking" || state.kind === "loading_question" ? IDLE : state;
    case "SPEAK_ERROR":
      return state.kind === "loading_question" || state.kind === "speaking"
        ? { kind: "error", message: event.message, retry: "speak" }
        : state;
    case "MIC_REQUEST":
      return BUSY.has(state.kind) ? state : { kind: "requesting_mic" };
    case "MIC_DENIED":
      return state.kind === "requesting_mic" ? { kind: "error", message: event.message, retry: null } : state;
    case "RECORD_STARTED":
      return state.kind === "requesting_mic" ? { kind: "recording" } : state;
    case "RECORD_CANCEL":
      return state.kind === "recording" || state.kind === "requesting_mic" ? IDLE : state;
    case "RECORD_STOPPED":
      return state.kind === "recording" ? { kind: "transcribing" } : state;
    case "TRANSCRIBED":
      return state.kind === "transcribing" ? IDLE : state;
    case "TRANSCRIBE_ERROR":
      return state.kind === "transcribing" ? { kind: "error", message: event.message, retry: "transcribe" } : state;
    case "RETRY_TRANSCRIBE":
      return state.kind === "error" && state.retry === "transcribe" ? { kind: "transcribing" } : state;
    default:
      return state;
  }
}

/** What the panel should show for the active professor. */
export function professorActivity(phase: VoicePhase, evaluating: boolean): "speaking" | "listening" | "considering" | "asking" {
  // While the answer is assessed and the next question's audio is prepared, the professor is "thinking".
  if (evaluating || phase.kind === "loading_question") return "considering";
  if (phase.kind === "speaking") return "speaking";
  if (phase.kind === "recording") return "listening";
  return "asking";
}

/** A short sentence for the screen-reader live region. */
export function announce(phase: VoicePhase, evaluating: boolean): string {
  if (evaluating) return "The professor is thinking about your answer.";
  switch (phase.kind) {
    case "loading_question":
      return "The professor is about to ask the next question.";
    case "speaking":
      return "The professor is asking the question.";
    case "needs_gesture":
      return "Press Play question to hear the question.";
    case "requesting_mic":
      return "Waiting for microphone permission.";
    case "recording":
      return "Recording your answer.";
    case "transcribing":
      return "Transcribing your answer.";
    case "error":
      return ""; // the visible alert announces the error itself
    default:
      return "";
  }
}

export function formatClock(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}
