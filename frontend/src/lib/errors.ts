// Turn an API error into a sentence for the student. The backend's own
// messages are already written for people (and never contain secrets), so
// they are used unless a clearer, more actionable wording exists here.

import { ApiError } from "../api/client";

const OVERRIDES: Record<string, string> = {
  NETWORK_ERROR: "Could not reach the ThesisGuard server. Check your connection and try again.",
  AI_DISABLED: "AI features are switched off on this ThesisGuard server, so this step is not available yet. Ask the administrator to enable them.",
  AI_TASK_NOT_CONFIGURED: "AI features are not fully configured on this server yet. Ask the administrator.",
  AI_MODEL_UNAVAILABLE: "The AI model this server is configured to use is not available yet. Ask the administrator to install it.",
  AI_PROVIDER_UNREACHABLE: "ThesisGuard could not reach its AI service. Please try again later, or ask the administrator to check it is running.",
  DATA_POLICY_CONSENT_REQUIRED:
    "This server is set to require consent before thesis content is sent to its AI service (REQUIRE_AI_CONSENT=true). Ask the administrator to turn that off in .env.",
  DATA_POLICY_DENIED: "The privacy policy on this server does not allow sending your thesis to the configured AI service.",
  ANALYSIS_ALREADY_RUNNING: "Another task for this thesis is already running. Please wait until it has finished.",
  RETRIEVAL_INDEX_UNAVAILABLE: "This thesis needs to be re-indexed before it can be analysed.",
  LITERATURE_SEARCH_DISABLED: "Literature search is switched off on this server.",
  INVALID_CREDENTIALS: "That email and password don't match an account.",
  INVALID_TOKEN: "Your session has expired. Please sign in again.",
  NOT_AUTHENTICATED: "Please sign in to continue.",
};

// Voice errors (CP13) are written for students by the backend, including the
// 5xx ones ("could not be transcribed this time..."): keep their wording.
const VOICE_CODES = new Set([
  "VOICE_DISABLED", "VOICE_UNAVAILABLE", "AUDIO_UNSUPPORTED", "AUDIO_TOO_LARGE", "AUDIO_TOO_LONG", "AUDIO_INVALID",
  "TRANSCRIPTION_FAILED", "SPEECH_FAILED",
]);

export function friendlyError(error: unknown): string {
  if (error instanceof ApiError) {
    if (OVERRIDES[error.code]) return OVERRIDES[error.code];
    if (VOICE_CODES.has(error.code)) return error.message;
    if (error.code.startsWith("AI_USAGE") || error.code.startsWith("PROVIDER_") || error.code === "LOCAL_RATE_LIMIT")
      return "The AI service is busy or its usage limit has been reached. Please try again later.";
    if (error.status === 404) return "This item doesn't exist, or it isn't yours.";
    if (error.status >= 500) return "Something went wrong on the server. Please try again in a moment.";
    return error.message;
  }
  return "Something went wrong. Please try again.";
}
