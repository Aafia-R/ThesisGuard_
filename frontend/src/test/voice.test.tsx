// CP13: the professor panel and the voice layer. The browser's microphone,
// MediaRecorder and audio playback don't exist in jsdom, so small stand-ins
// replace them; every backend request goes to the mocked API (no network).

import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ProfessorPanel } from "../components/ProfessorPanel";
import { IDLE, announce, formatClock, professorActivity, voiceReducer, type VoicePhase } from "../voice/machine";
import { documentRoutes, fail, mockApi, ok, renderApp } from "./helpers";

// --- browser stand-ins -------------------------------------------------------------------------------------

class FakeRecorder {
  static isTypeSupported = (type: string) => type.startsWith("audio/webm");
  static instances: FakeRecorder[] = [];
  state = "inactive";
  mimeType: string;
  ondataavailable: ((event: { data: Blob }) => void) | null = null;
  onstop: (() => void) | null = null;
  constructor(_stream: unknown, options?: { mimeType?: string }) {
    this.mimeType = options?.mimeType ?? "audio/webm";
    FakeRecorder.instances.push(this);
  }
  start() {
    this.state = "recording";
  }
  stop() {
    this.state = "inactive";
    setTimeout(() => {
      this.ondataavailable?.({ data: new Blob(["spoken answer audio"], { type: this.mimeType }) });
      this.onstop?.();
    }, 0);
  }
}

const tracks = { stopped: 0 };
let micBehaviour: "allow" | "deny" = "allow";
const playCalls: string[] = [];
let playBehaviour: "play" | "block" = "play";

beforeEach(() => {
  FakeRecorder.instances = [];
  tracks.stopped = 0;
  micBehaviour = "allow";
  playBehaviour = "play";
  playCalls.length = 0;
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      getUserMedia: vi.fn(async () => {
        if (micBehaviour === "deny") throw new DOMException("denied", "NotAllowedError");
        return { getTracks: () => [{ stop: () => (tracks.stopped += 1) }] };
      }),
    },
  });
  let counter = 0;
  URL.createObjectURL = vi.fn(() => `blob:clip-${++counter}`);
  URL.revokeObjectURL = vi.fn();
  vi.spyOn(HTMLMediaElement.prototype, "play").mockImplementation(function (this: HTMLMediaElement) {
    playCalls.push(this.src);
    return playBehaviour === "block" ? Promise.reject(new DOMException("blocked", "NotAllowedError")) : Promise.resolve();
  });
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

// --- fixtures ----------------------------------------------------------------------------------------------

const VOICE_ON = {
  enabled: true,
  speech: { available: true, reason: null },
  transcription: { available: true, reason: null },
  language: "en",
  max_seconds: 180,
  max_bytes: 10485760,
  accepted_types: ["audio/webm", "audio/ogg", "audio/mp4"],
  local_only: true,
};
const VOICE_NOT_SET_UP = {
  ...VOICE_ON,
  enabled: true,
  speech: { available: false, reason: "No speech-synthesis model is configured (VOICE_TTS_MODEL_PATH, VOICE_TTS_VOICES_PATH)." },
  transcription: { available: false, reason: "Speech recognition (faster-whisper) is not installed on this server." },
};

const TURN = (id: number, overrides: Record<string, unknown> = {}) => ({
  turn_id: id, position: id - 1, kind: "question", question_id: 1, aspect: "methodology", examiner: "research_critic",
  prompt: `Why does question ${id} matter for your contribution?`, why_chosen: {}, answer: null, evaluation_status: "awaiting_answer",
  outcome: null, addressed_points: null, feedback: null, acknowledged_limitation: null, mastery_before: null,
  mastery_after: null, error_code: null, ...overrides,
});
const SESSION = (overrides: Record<string, unknown> = {}) => ({
  session_id: 5, set_id: 4, status: "active", current_turn: TURN(1), turns: [TURN(1)], mastery: {}, turns_used: 1,
  max_turns: 10, notices: [], created_at: "2026-11-21T10:00:00Z", finished_at: null, ...overrides,
});
const SPEECH = "GET /documents/7/viva/sessions/5/turns/1/speech";
const TRANSCRIBE = "POST /documents/7/viva/sessions/5/turns/1/transcribe";
const ANSWER = "POST /documents/7/viva/sessions/5/answers";
const WAV = { status: 200, body: "RIFF-audio" };

function routes(extra: Record<string, unknown> = {}, voice: unknown = VOICE_ON) {
  return documentRoutes({
    "GET /documents/7/questions?include_candidates=true": ok({ question_set: null, questions: [] }),
    "GET /voice/status": ok(voice),
    "GET /documents/7/viva/sessions/5": ok(SESSION()),
    [SPEECH]: WAV,
    ...(extra as Record<string, never>),
  });
}

const transcript = (text: string) => ok({ text, duration_seconds: 6.2, language: "en", review_required: true, notice: "Check it." });

async function openSession() {
  renderApp("/documents/7/viva/5");
  return screen.findByRole("heading", { name: "Why does question 1 matter for your contribution?" });
}

// --- the pure state machine ----------------------------------------------------------------------------------

describe("voice state machine", () => {
  const run = (events: Parameters<typeof voiceReducer>[1][], from: VoicePhase = IDLE) => events.reduce(voiceReducer, from);

  it("follows the turn: speak, record, transcribe", () => {
    expect(run([{ type: "SPEAK_REQUEST" }, { type: "SPEAK_PLAYING" }]).kind).toBe("speaking");
    expect(run([{ type: "SPEAK_REQUEST" }, { type: "SPEAK_PLAYING" }, { type: "SPEAK_DONE" }]).kind).toBe("idle");
    expect(run([{ type: "SPEAK_REQUEST" }, { type: "SPEAK_BLOCKED" }]).kind).toBe("needs_gesture");
    expect(run([{ type: "MIC_REQUEST" }, { type: "RECORD_STARTED" }, { type: "RECORD_STOPPED" }]).kind).toBe("transcribing");
    expect(run([{ type: "MIC_REQUEST" }, { type: "RECORD_STARTED" }, { type: "RECORD_STOPPED" }, { type: "TRANSCRIBED" }]).kind).toBe("idle");
    expect(run([{ type: "MIC_REQUEST" }, { type: "RECORD_STARTED" }, { type: "RECORD_CANCEL" }]).kind).toBe("idle");
  });

  it("never talks over the student and refuses impossible transitions", () => {
    const recording = run([{ type: "MIC_REQUEST" }, { type: "RECORD_STARTED" }]);
    expect(voiceReducer(recording, { type: "SPEAK_REQUEST" })).toBe(recording);
    expect(voiceReducer(recording, { type: "MIC_REQUEST" })).toBe(recording);
    expect(voiceReducer(IDLE, { type: "RECORD_STOPPED" })).toBe(IDLE);
    expect(voiceReducer(IDLE, { type: "TRANSCRIBED" })).toBe(IDLE);
  });

  it("keeps errors retryable and resets on a new turn", () => {
    const failed = run([{ type: "MIC_REQUEST" }, { type: "RECORD_STARTED" }, { type: "RECORD_STOPPED" }, { type: "TRANSCRIBE_ERROR", message: "x" }]);
    expect(failed).toEqual({ kind: "error", message: "x", retry: "transcribe" });
    expect(voiceReducer(failed, { type: "RETRY_TRANSCRIBE" }).kind).toBe("transcribing");
    expect(run([{ type: "MIC_REQUEST" }, { type: "MIC_DENIED", message: "no" }])).toEqual({ kind: "error", message: "no", retry: null });
    expect(voiceReducer(failed, { type: "RESET" })).toBe(IDLE);
    expect(voiceReducer(failed, { type: "DISMISS" })).toBe(IDLE);
  });

  it("describes the panel and the live region", () => {
    expect(professorActivity({ kind: "speaking" }, false)).toBe("speaking");
    expect(professorActivity({ kind: "recording" }, false)).toBe("listening");
    expect(professorActivity({ kind: "recording" }, true)).toBe("considering");
    expect(professorActivity(IDLE, false)).toBe("asking");
    expect(announce({ kind: "recording" }, false)).toBe("Recording your answer.");
    expect(announce({ kind: "error", message: "x", retry: null }, false)).toBe(""); // the alert announces errors
    expect(formatClock(0)).toBe("0:00");
    expect(formatClock(185.7)).toBe("3:05");
  });
});

// --- the panel ---------------------------------------------------------------------------------------------

describe("professor panel", () => {
  it("shows all three professors, highlights the active one and shows the others listening", () => {
    render(<ProfessorPanel active="research_critic" activity="speaking" />);
    const panel = screen.getByRole("region", { name: "Examination panel" });
    const members = within(panel).getAllByRole("listitem");
    expect(members.map((m) => m.querySelector(".prof__name")?.textContent)).toEqual([
      "Prof. Eleanor Hart", "Prof. Daniel Okafor", "Prof. Mei Lin Chen",
    ]);
    expect(members.map((m) => m.querySelector(".prof__role")?.textContent)).toEqual([
      "Research Methodologist", "Research Critic", "Technical Examiner",
    ]);
    expect(within(panel).getByRole("listitem", { current: true })).toHaveTextContent("Research Critic");
    expect(screen.getByTestId("status-research_critic")).toHaveTextContent("Speaking");
    expect(screen.getByTestId("status-research_methodologist")).toHaveTextContent("Listening");
    expect(screen.getByTestId("status-technical_examiner")).toHaveTextContent("Listening");
    expect(members[1].className).toContain("prof--speaking");
    members.forEach((member) => expect(member.querySelector("img")).toHaveAttribute("alt", "")); // decorative
  });

  it("highlights a card only while its professor speaks, and never animates a face", () => {
    const { rerender } = render(<ProfessorPanel active="technical_examiner" activity="listening" />);
    const card = () => screen.getByRole("listitem", { current: true });
    expect(card()).toHaveTextContent("Prof. Mei Lin Chen");
    expect(card().className).toContain("prof--active");
    expect(card().className).not.toContain("prof--speaking");         // current examiner, but not speaking
    expect(card().querySelector(".prof__sound")).toBeNull();
    rerender(<ProfessorPanel active="technical_examiner" activity="speaking" />);
    expect(card().className).toContain("prof--speaking");
    expect(card().querySelector(".prof__sound")).not.toBeNull();       // the sound indicator sits by the status text
    expect(card().querySelector(".prof__portrait .prof__sound, .prof__ring")).toBeNull();   // nothing moves on the portrait
    expect(screen.getAllByRole("listitem").filter((li) => li.className.includes("prof--speaking"))).toHaveLength(1);
  });

  it("has no active professor once the session is over", () => {
    render(<ProfessorPanel active={null} activity="asking" />);
    expect(screen.queryByRole("listitem", { current: true })).toBeNull();
    expect(screen.queryByTestId("status-research_critic")).toBeNull();
  });
});

// --- the session page with voice ----------------------------------------------------------------------------

describe("voice viva", () => {
  it("without voice the student can still answer by typing, and no audio is requested", async () => {
    const api = mockApi(routes({}, VOICE_NOT_SET_UP));
    await openSession();
    expect(screen.queryByText(/faster-whisper\) is not installed|Type your answer for now/)).toBeNull();   // no technical reason shown
    expect(screen.getByText("Voice answers aren't set up on this server, so type your answer.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Record your answer" })).toBeNull();          // no mic button in the call bar
    expect(screen.queryByRole("button", { name: /Answer by voice/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /Play question/ })).toBeNull();
    expect(screen.getByLabelText("Your answer")).toBeEnabled();
    expect(api.count(SPEECH)).toBe(0);
  });

  it("the active professor reads the exact turn aloud (only the turn id is sent); stopping it opens the mic", async () => {
    const api = mockApi(routes());
    await openSession();
    await waitFor(() => expect(playCalls).toHaveLength(1));
    expect(api.calls.find((c) => c.path.endsWith("/speech"))!.path).toBe("/documents/7/viva/sessions/5/turns/1/speech");
    expect(await screen.findByText(/Research Critic is speaking/)).toBeInTheDocument();
    expect(screen.getByRole("listitem", { current: true })).toHaveTextContent("Speaking");
    expect(screen.queryByText(/Listening…/)).toBeNull();                        // no recording while the professor speaks
    await userEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(await screen.findByText(/Listening…/)).toBeInTheDocument();           // the student's turn starts by itself
    expect(api.count(SPEECH)).toBe(1);
  });

  it("when the question audio ends, the microphone opens by itself", async () => {
    mockApi(routes());
    await openSession();
    await waitFor(() => expect(playCalls).toHaveLength(1));
    const audio = (HTMLMediaElement.prototype.play as unknown as { mock: { contexts: HTMLMediaElement[] } }).mock.contexts[0];
    act(() => audio.onended?.(new Event("ended")));
    expect(await screen.findByText(/Listening…/)).toBeInTheDocument();
    expect(FakeRecorder.instances).toHaveLength(1);
    expect(await screen.findByRole("timer", { name: /^Time left to answer [45]:\d\d$/ })).toBeInTheDocument();
  });

  it("asks for a click when the browser blocks autoplay", async () => {
    playBehaviour = "block";
    mockApi(routes());
    await openSession();
    expect(await screen.findByText("Your browser needs a click to play audio.")).toBeInTheDocument();
    playBehaviour = "play";
    await userEvent.click(screen.getByRole("button", { name: "Play question" }));
    expect(await screen.findByText(/is speaking/)).toBeInTheDocument();
  });

  it("explains a speech failure, keeps the text question, and can retry", async () => {
    mockApi(routes({ [SPEECH]: [fail(502, "SPEECH_FAILED", "The question could not be read aloud this time. The text is shown on screen."), WAV] }));
    await openSession();
    expect(await screen.findByText(/could not be read aloud/)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /question 1 matter/ })).toBeVisible(); // captions always shown
    await userEvent.click(screen.getByRole("button", { name: "Try playing again" }));
    await waitFor(() => expect(playCalls).toHaveLength(1));
  });

  it("the mic opens by itself; Submit stops, transcribes and sends the answer once, with no review step", async () => {
    const api = mockApi(
      routes({
        [TRANSCRIBE]: transcript("The contribution is the rehearsal protocol"),
        [ANSWER]: ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "x", evaluation_status: "queued" }) }), 202),
      }),
    );
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    expect(await screen.findByText(/Listening… 0:00/)).toBeInTheDocument();      // no click needed
    expect(screen.getByRole("meter", { name: "Microphone level" })).toBeInTheDocument();
    expect(screen.getByRole("listitem", { current: true })).toHaveTextContent("Listening to you");
    await userEvent.dblClick(screen.getByRole("button", { name: "Submit answer" }));
    await waitFor(() => expect(api.count(ANSWER)).toBe(1));
    expect(tracks.stopped).toBe(1); // the microphone is released
    const sent = api.calls.find((c) => c.path.endsWith("/transcribe"))!;
    expect(sent.headers["Content-Type"]).toBe("audio/webm;codecs=opus");
    expect(screen.queryByRole("checkbox")).toBeNull();
    expect(api.calls.find((c) => c.method === "POST" && c.path.endsWith("/answers"))!.body).toEqual({
      turn_id: 1,
      answer: "The contribution is the rehearsal protocol",
    });
  });

  it("keeps the recording in memory for one retry when transcription fails", async () => {
    const api = mockApi(
      routes({
        [TRANSCRIBE]: [fail(502, "TRANSCRIPTION_FAILED", "Your answer could not be transcribed this time. Please try again, or type your answer."), transcript("Second time lucky.")],
        [ANSWER]: ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "x", evaluation_status: "queued" }) }), 202),
      }),
    );
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    await userEvent.click(await screen.findByRole("button", { name: "Submit answer" }));
    expect(await screen.findByText(/could not be transcribed this time/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Try transcribing again" }));
    await waitFor(() => expect(api.count(ANSWER)).toBe(1));
    expect(api.count(TRANSCRIBE)).toBe(2);
    expect(FakeRecorder.instances).toHaveLength(1); // the same recording, not a new one
  });

  it("a denied microphone falls back to typing", async () => {
    micBehaviour = "deny";
    const api = mockApi(routes({ [ANSWER]: ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "x", evaluation_status: "queued" }) }), 202) }));
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    expect(await screen.findByText(/Microphone access was blocked/)).toBeInTheDocument();   // tried by itself
    await userEvent.type(screen.getByLabelText("Your answer"), "A typed answer.");
    await userEvent.click(screen.getByRole("button", { name: "Submit answer" }));
    await waitFor(() => expect(api.count(ANSWER)).toBe(1));
    expect(api.count(TRANSCRIBE)).toBe(0);
  });

  it("cancelling a recording discards it", async () => {
    const api = mockApi(routes());
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    await userEvent.click(await screen.findByRole("button", { name: "Cancel recording" }));
    expect(await screen.findByRole("button", { name: "Record your answer" })).toBeInTheDocument();
    await act(async () => new Promise((resolve) => setTimeout(resolve, 20)));
    expect(api.count(TRANSCRIBE)).toBe(0);
    expect(tracks.stopped).toBe(1);
  });

  it("says so when no words were recognised", async () => {
    mockApi(routes({ [TRANSCRIBE]: transcript("   ") }));
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    await userEvent.click(await screen.findByRole("button", { name: "Submit answer" }));
    expect(await screen.findByText(/No words were recognised/)).toBeInTheDocument();
    expect(screen.queryByLabelText("Your answer")).toBeNull();           // voice-first: no empty text box
    expect(screen.getByRole("button", { name: /Type your answer instead/ })).toBeInTheDocument();
  });

  it("at the recorder's limit, the answer is transcribed and submitted automatically", async () => {
    const api = mockApi(routes({ "GET /voice/status": ok({ ...VOICE_ON, max_seconds: 1 }), [TRANSCRIBE]: transcript("Stopped at the limit."),
      [ANSWER]: ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "x", evaluation_status: "queued" }) }), 202) }));
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    await waitFor(() => expect(api.count(ANSWER)).toBe(1), { timeout: 3000 });
    expect(api.calls.find((c) => c.path.endsWith("/answers"))!.body).toEqual({ turn_id: 1, answer: "Stopped at the limit." });
  });

  it("when the answer time runs out with nothing said, it is submitted as no answer", async () => {
    const api = mockApi(routes({ "GET /voice/status": ok({ ...VOICE_ON, answer_time_limit_seconds: 1 }), [TRANSCRIBE]: transcript("  "),
      [ANSWER]: ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "x", evaluation_status: "queued" }) }), 202) }));
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    await waitFor(() => expect(api.count(ANSWER)).toBe(1), { timeout: 4000 });
    expect(api.calls.find((c) => c.path.endsWith("/answers"))!.body).toEqual({ turn_id: 1, answer: "(No answer given in time.)" });
  });

  it("a typed answer is submitted automatically when the time runs out, and survives a reload until then", async () => {
    sessionStorage.setItem("thesisguard.draft.5.1", "Saved before the reload.");
    const api = mockApi(routes({ "GET /voice/status": ok({ ...VOICE_ON, answer_time_limit_seconds: 1 }),
      [ANSWER]: ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "x", evaluation_status: "queued" }) }), 202) }));
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    expect(await screen.findByDisplayValue("Saved before the reload.")).toBeInTheDocument();
    await waitFor(() => expect(api.count(ANSWER)).toBe(1), { timeout: 4000 });
    expect(api.calls.find((c) => c.path.endsWith("/answers"))!.body).toEqual({ turn_id: 1, answer: "Saved before the reload." });
    expect(sessionStorage.getItem("thesisguard.draft.5.1")).toBeNull();          // cleared once submitted
  });

  it("announces voice states to screen readers", async () => {
    mockApi(routes());
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    const live = document.querySelector('[aria-live="polite"]')!;
    await waitFor(() => expect(live).toHaveTextContent("Recording your answer."));
  });
});

// --- the call screen (2026-12-04) ---------------------------------------------------------------------------

describe("defence session as a call", () => {
  it("shows the call bar: mic, typing, mute and a red hang-up (no conversation toggle)", async () => {
    mockApi(routes());
    playBehaviour = "block";                                         // nothing plays, so the mic stays closed for now
    await openSession();
    await screen.findByText("Your browser needs a click to play audio.");
    expect(screen.getByRole("heading", { name: "Defence Session" })).toBeInTheDocument();
    expect(screen.getByLabelText(/^Call time \d+:\d\d$/)).toBeInTheDocument();
    const bar = screen.getByRole("toolbar", { name: "Call controls" });
    const names = within(bar).getAllByRole("button").map((b) => b.getAttribute("aria-label"));
    expect(names).toEqual(["Record your answer", "Type your answer instead", "Mute professors' voice", "End session"]);
    // Voice is the default: no answer box until the student records or chooses to type.
    expect(screen.queryByLabelText("Your answer")).toBeNull();
    await userEvent.click(within(bar).getByRole("button", { name: "Mute professors' voice" }));
    expect(within(bar).getByRole("button", { name: "Unmute professors' voice" })).toHaveAttribute("title", "Unmute professors' voice");
  });

  it("the keyboard button switches to typing and back; a typed answer uses the normal submit", async () => {
    const api = mockApi(routes({ [ANSWER]: ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "Typed.", evaluation_status: "queued" }) })) }));
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    await openSession();
    await screen.findByText(/Listening…/);                             // the mic opened by itself
    const keyboard = screen.getByRole("button", { name: "Type your answer instead" });
    await userEvent.click(keyboard);                                   // stops listening, shows the box
    expect(keyboard).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByText(/Listening…/)).toBeNull();
    expect(screen.getByLabelText("Your answer")).toBeInTheDocument();
    await userEvent.click(keyboard);                                   // nothing typed yet: back to voice
    expect(screen.queryByLabelText("Your answer")).toBeNull();
    await userEvent.click(keyboard);
    await userEvent.type(screen.getByLabelText("Your answer"), "Typed.");
    await userEvent.click(screen.getByRole("button", { name: "Submit answer" }));
    await waitFor(() => expect(api.count(ANSWER)).toBe(1));
    expect(api.calls.find((c) => c.path.endsWith("/answers"))!.body).toEqual({ turn_id: 1, answer: "Typed." });
  });

  it("the conversation panel shows questions, answers and feedback in order", async () => {
    const earlier = TURN(1, { answer: "We sampled 40 candidates.", evaluation_status: "evaluated", outcome: "strong", feedback: "Clear." });
    mockApi(routes({ "GET /documents/7/viva/sessions/5": ok(SESSION({ current_turn: TURN(2), turns: [earlier, TURN(2)], turns_used: 2 })) }));
    sessionStorage.setItem("thesisguard.speakQuestions", "off");
    renderApp("/documents/7/viva/5");
    const panel = await screen.findByRole("complementary", { name: "Conversation" });
    const bubbles = Array.from(panel.querySelectorAll(".chat__bubble p")).map((el) => el.textContent);
    expect(bubbles).toEqual([
      "Why does question 1 matter for your contribution?",
      "We sampled 40 candidates.",
      "Why does question 2 matter for your contribution?",
    ]);
    expect(within(panel).getAllByText("Research Critic · Methodology").length).toBe(2);
    expect(within(panel).getByText("You")).toBeInTheDocument();
    // Questions are grey bubbles, answers green, and feedback has its own labelled card.
    expect(within(panel).getByText("Feedback").closest(".chat__feedback")).not.toBeNull();
    // The current question's actions and the answer box live in the panel too; the stage only has the examiners.
    expect(within(panel).getByRole("button", { name: /Play question|Replay question/ })).toBeInTheDocument();
    const stage = screen.getByRole("region", { name: "Call" });
    expect(within(stage).queryByText(/question \d matter/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Show conversation" })).toBeNull();     // always visible, no toggle
  });

  it("the speaking professor is highlighted on the call while the question plays", async () => {
    mockApi(routes());
    await openSession();
    expect(await screen.findByText(/Research Critic is speaking|Prof. Daniel Okafor is speaking/)).toBeInTheDocument();
    const critic = screen.getByTestId("status-research_critic").closest("li")!;
    expect(critic.className).toContain("prof--speaking");
    expect(screen.getByRole("region", { name: "Examination panel" }).className).toContain("panel-room--call");
  });
});
