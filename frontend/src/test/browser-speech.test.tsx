// On-device browser speech for the voice viva. jsdom has no speechSynthesis, so a
// small fake stands in; every backend request goes to the mocked API (no network).

import { act, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { localEnglishVoices, speakableText, speechChunks, voiceForProfessor } from "../voice/useBrowserSpeech";
import { documentRoutes, mockApi, ok, renderApp } from "./helpers";

// --- a fake speechSynthesis ---------------------------------------------------------------------------------

type FakeVoice = { name: string; lang: string; localService: boolean; default: boolean; voiceURI: string };
const voice = (name: string, lang: string, localService: boolean): FakeVoice =>
  ({ name, lang, localService, default: false, voiceURI: name });

class FakeUtterance {
  text: string;
  voice: FakeVoice | null = null;
  lang = "";
  pitch = 1;
  rate = 1;
  onstart: (() => void) | null = null;
  onend: (() => void) | null = null;
  onerror: ((event: { error: string }) => void) | null = null;
  constructor(text: string) {
    this.text = text;
  }
}

let voices: FakeVoice[] = [];
let speakBehaviour: "start" | "not-allowed" = "start";
const spoken: FakeUtterance[] = [];
const synth = {
  getVoices: () => voices,
  speak: vi.fn((utterance: FakeUtterance) => {
    spoken.push(utterance);
    setTimeout(() => (speakBehaviour === "start" ? utterance.onstart?.() : utterance.onerror?.({ error: "not-allowed" })), 0);
  }),
  cancel: vi.fn(),
  addEventListener: vi.fn(),
  removeEventListener: vi.fn(),
};

beforeEach(() => {
  voices = [];
  speakBehaviour = "start";
  spoken.length = 0;
  synth.speak.mockClear();
  vi.stubGlobal("speechSynthesis", synth);
  vi.stubGlobal("SpeechSynthesisUtterance", FakeUtterance);
  vi.stubGlobal("MediaRecorder", class {
    static isTypeSupported = () => true;
    state = "inactive";
    mimeType = "audio/webm";
    ondataavailable: ((event: { data: Blob }) => void) | null = null;
    onstop: (() => void) | null = null;
    start() { this.state = "recording"; }
    stop() { this.state = "inactive"; setTimeout(() => { this.ondataavailable?.({ data: new Blob(["a"]) }); this.onstop?.(); }, 0); }
  });
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: () => undefined }] })) },
  });
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia: vi.fn() } });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

// --- fixtures ----------------------------------------------------------------------------------------------

const VOICE = (speech: boolean) => ({
  enabled: true,
  speech: { available: speech, reason: speech ? null : "No speech-synthesis model is configured." },
  transcription: { available: true, reason: null },
  language: "en", max_seconds: 180, max_bytes: 10485760, accepted_types: ["audio/webm"], local_only: true,
});
const TURN = {
  turn_id: 1, position: 0, kind: "question", question_id: 1, aspect: "methodology", examiner: "research_critic",
  prompt: "Why was a pre-test and post-test design chosen?", why_chosen: {}, answer: null, evaluation_status: "awaiting_answer",
  outcome: null, addressed_points: null, feedback: null, acknowledged_limitation: null, mastery_before: null,
  mastery_after: null, error_code: null,
};
const SESSION = {
  session_id: 5, set_id: 4, status: "active", current_turn: TURN, turns: [TURN], mastery: {}, turns_used: 1,
  max_turns: 10, notices: [], created_at: "2026-11-21T10:00:00Z", finished_at: null,
};
const SPEECH = "GET /documents/7/viva/sessions/5/turns/1/speech";
const ANSWER = "POST /documents/7/viva/sessions/5/answers";

function routes(serverSpeech: boolean, extra: Record<string, unknown> = {}) {
  return documentRoutes({
    "GET /documents/7/questions?include_candidates=true": ok({ question_set: null, questions: [] }),
    "GET /voice/status": ok(VOICE(serverSpeech)),
    "GET /documents/7/viva/sessions/5": ok(SESSION),
    [SPEECH]: { status: 200, body: "RIFF-audio" },
    ...(extra as Record<string, never>),
  });
}

async function openSession() {
  renderApp("/documents/7/viva/5");
  return screen.findByRole("heading", { name: TURN.prompt });
}

// --- pure helpers ------------------------------------------------------------------------------------------

describe("clear speech", () => {
  it("cleans text for speaking: plain hyphens and spaces, no internal labels, spelled-out abbreviations", () => {
    expect(speakableText("The pre‑test and post‑test (D1, p. 6), e.g. a t‑test vs. a control?"))
      .toBe("The pre-test and post-test, for example a t-test versus a control?");
  });

  it("speaks sentence by sentence, and splits a very long sentence at a comma or space", () => {
    expect(speechChunks("First point. Second point? Third!")).toEqual(["First point.", "Second point?", "Third!"]);
    const long = `${"word ".repeat(30)}, ${"more ".repeat(30)}end.`;
    const chunks = speechChunks(long);
    expect(chunks.length).toBeGreaterThan(1);
    expect(chunks.every((c) => c.length <= 180)).toBe(true);
    expect(chunks.join(" ").replace(/\s+/g, " ")).toBe(speakableText(long).replace(/\s+/g, " "));
  });

  it("prefers clear voices and never uses novelty voices", () => {
    const all = [voice("Bad News", "en-US", true), voice("Zarvox", "en-US", true), voice("Aaron Basic", "en-US", true),
                 voice("Microsoft Zira - English (United States)", "en-US", true),
                 voice("Samantha (Enhanced)", "en-US", true)] as unknown as SpeechSynthesisVoice[];
    expect(localEnglishVoices(all).map((v) => v.name)).toEqual([
      "Samantha (Enhanced)", "Microsoft Zira - English (United States)", "Aaron Basic"]);
  });
});

describe("voice choice", () => {
  it("keeps only on-device English voices, in a stable order", () => {
    const all = [voice("Zed Online", "en-US", false), voice("Bea", "en-GB", true), voice("Aria", "en-US", true),
                 voice("Hans", "de-DE", true)] as unknown as SpeechSynthesisVoice[];
    expect(localEnglishVoices(all).map((v) => v.name)).toEqual(["Aria", "Bea"]);   // equal quality: by name
  });

  it("gives the professors different voices when there are enough", () => {
    const local = [voice("A", "en-US", true), voice("B", "en-US", true), voice("C", "en-GB", true)] as unknown as SpeechSynthesisVoice[];
    const chosen = ["research_methodologist", "research_critic", "technical_examiner"].map((k) => voiceForProfessor(k, local)?.name);
    expect(new Set(chosen).size).toBe(3);
    expect(voiceForProfessor("research_critic", [])).toBeNull();
  });
});

// --- the session page --------------------------------------------------------------------------------------

describe("browser speech in the viva", () => {
  it("reads the stored question with an on-device voice, highlights the speaker, and asks the server for nothing", async () => {
    voices = [voice("Local One", "en-US", true), voice("Local Two", "en-GB", true), voice("Cloud", "en-US", false)];
    const api = mockApi(routes(false));                                 // no server voice: the browser speaks
    await openSession();
    await waitFor(() => expect(spoken).toHaveLength(1));
    const utterance = spoken[0];
    expect(utterance.text).toBe(TURN.prompt);                        // exactly the stored prompt
    expect(utterance.voice?.localService).toBe(true);                // never an online voice
    expect(utterance.pitch).toBe(1);                                  // natural pitch, for clarity
    expect(utterance.rate).toBeCloseTo(0.95);
    expect(await screen.findByText(/Research Critic is speaking/)).toBeInTheDocument();
    const speaking = screen.getByRole("listitem", { current: true });
    expect(speaking).toHaveTextContent("Prof. Daniel Okafor");
    expect(speaking.className).toContain("prof--speaking");
    expect(api.count(SPEECH)).toBe(0);                                // no server audio needed
    act(() => utterance.onend?.());
    await waitFor(() => expect(screen.getByRole("listitem", { current: true }).className).not.toContain("prof--speaking"));
  });

  it("reads a long question in sentences, and finishes only after the last one", async () => {
    voices = [voice("Local One", "en-US", true)];
    mockApi(documentRoutes({
      "GET /documents/7/questions?include_candidates=true": ok({ question_set: null, questions: [] }),
      "GET /voice/status": ok(VOICE(false)),
      "GET /documents/7/viva/sessions/5": ok({ ...SESSION, current_turn: { ...TURN, prompt: "First part. Second part?" },
                                             turns: [{ ...TURN, prompt: "First part. Second part?" }] }),
    }));
    renderApp("/documents/7/viva/5");
    await waitFor(() => expect(spoken).toHaveLength(1));
    expect(spoken[0].text).toBe("First part.");
    act(() => spoken[0].onend?.());
    await waitFor(() => expect(spoken).toHaveLength(2));
    expect(spoken[1].text).toBe("Second part?");
    expect(await screen.findByText(/is speaking/)).toBeInTheDocument();          // still speaking between sentences
    act(() => spoken[1].onend?.());
    await waitFor(() => expect(screen.queryByText(/is speaking/)).toBeNull());
  });

  it("prefers the local server voice when it is installed, even with on-device voices available", async () => {
    voices = [voice("Local One", "en-US", true)];
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
    URL.createObjectURL = vi.fn(() => "blob:clip");
    URL.revokeObjectURL = vi.fn();
    const api = mockApi(routes(true));
    await openSession();
    await waitFor(() => expect(api.count(SPEECH)).toBe(1));
    expect(synth.speak).not.toHaveBeenCalled();
  });

  it("never lets the browser voice speak first while the server voice status is still loading", async () => {
    voices = [voice("Local One", "en-US", true)];
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
    URL.createObjectURL = vi.fn(() => "blob:clip");
    URL.revokeObjectURL = vi.fn();
    const api = mockApi(routes(true));
    const answer = api.fetchMock.getMockImplementation()!;
    api.fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).includes("/voice/status")) await new Promise((resolve) => setTimeout(resolve, 80));   // status arrives late
      return answer(input, init);
    });
    await openSession();
    await waitFor(() => expect(api.count(SPEECH)).toBe(1));          // the professor's server voice
    expect(synth.speak).not.toHaveBeenCalled();                     // never the browser's own voice
  });

  it("refuses online-only voices and uses the local server voice instead", async () => {
    voices = [voice("Cloud A", "en-US", false), voice("Cloud B", "en-GB", false)];
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
    URL.createObjectURL = vi.fn(() => "blob:clip");
    URL.revokeObjectURL = vi.fn();
    const api = mockApi(routes(true));
    await openSession();
    await waitFor(() => expect(api.count(SPEECH)).toBe(1), { timeout: 3000 });
    expect(synth.speak).not.toHaveBeenCalled();
  });

  it("with only online voices and no server voice, shows captions and says why", async () => {
    voices = [voice("Cloud A", "en-US", false)];
    const api = mockApi(routes(false));
    await openSession();
    await waitFor(() => expect(screen.queryByRole("button", { name: /Play question/ })).toBeNull(), { timeout: 3000 });
    await new Promise((resolve) => setTimeout(resolve, 1700));                 // past the voice-loading wait
    expect(synth.speak).not.toHaveBeenCalled();
    expect(api.count(SPEECH)).toBe(0);
    expect(screen.getByRole("heading", { name: TURN.prompt })).toBeVisible();   // the caption is always there
  });

  it("asks for a click when the browser refuses to speak without one", async () => {
    voices = [voice("Local One", "en-US", true)];
    speakBehaviour = "not-allowed";
    mockApi(routes(false));
    await openSession();
    expect(await screen.findByText("Your browser needs a click to play audio.")).toBeInTheDocument();
    speakBehaviour = "start";
    await userEvent.click(screen.getByRole("button", { name: "Play question" }));
    expect(await screen.findByText(/is speaking/)).toBeInTheDocument();
  });
});

describe("voice-first answering", () => {
  it("shows no text box until needed, and the typed fallback is for this answer only", async () => {
    voices = [voice("Local One", "en-US", true)];
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    const api = mockApi(routes(false, {
      [ANSWER]: ok({ ...SESSION, status: "evaluating", current_turn: { ...TURN, answer: "x", evaluation_status: "queued" } }, 202),
    }));
    await openSession();
    // Question audio muted: the microphone opens by itself; no text box.
    expect(await screen.findByRole("button", { name: "Submit answer" })).toBeInTheDocument();
    expect(screen.queryByLabelText("Your answer")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: /Type your answer instead/ }));   // stops listening
    await userEvent.type(screen.getByLabelText("Your answer"), "Randomisation was impossible here.");
    expect(screen.getByText(/· typed/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Submit answer" }));
    await waitFor(() => expect(api.count(ANSWER)).toBe(1));
    expect(api.count("POST /documents/7/viva/sessions/5/turns/1/transcribe")).toBe(0);
  });
});
