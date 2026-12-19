import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { documentRoutes, fail, mockApi, ok, renderApp } from "./helpers";

const SET = (status: string, done: string[] = ["methodology", "results"]) => ({
  set_id: 4, job_id: 12, status, aspects: ["methodology", "results"], aspects_done: done, use_literature: true,
  current_content: true, csp: { version: 2, node_budget: 200000 }, coverage: { selection: { nodes: 4321 } },
  relaxed: ["B3"], notices: [
    "Relaxed B3: difficulty balance (at most half 'justify'; a probe/challenge per covered aspect) could not be met.",
    "Aspect 'limitations': no question selected (constraints).",
    "The selection search reached its node budget (200000): ...",
  ],
  selected_count: 2, attempts: 1, error_code: null, created_at: "2026-11-21T09:00:00Z", finished_at: "2026-11-21T09:05:00Z",
});

const QUESTION = (id: number, overrides: Record<string, unknown> = {}) => ({
  question_id: id, rank: id, selected: true, aspect: "methodology", category: "methodology", difficulty: "challenge",
  examiner: "research_methodologist", text: `Why was design ${id} chosen over a randomised one?`,
  thesis_evidence: [{ page_number: 6, quote: "The study used a quasi-experimental design." }],
  external_references: [{ work_id: 1, title: "Rehearsal and viva confidence", doi: "10.1000/abc", basis: "metadata", verification: "crossref_verified", retracted: false }],
  examiner_reasoning: "Quasi-experiments invite questions about the missing control group.",
  literature_link: null, expected_answer_points: ["Names the threat", "Justifies the choice"], rubric: {}, follow_ups: ["What would a control group change?"],
  valid: true, invalid_reasons: [], ...overrides,
});

const QUESTIONS = { question_set: SET("succeeded"), questions: [QUESTION(1), QUESTION(2, { valid: false, invalid_reasons: ["thesis_quote_changed"] })], notice: "Questions are AI-generated." };

const TURN = (id: number, overrides: Record<string, unknown> = {}) => ({
  turn_id: id, position: id - 1, kind: "question", question_id: 1, aspect: "methodology", examiner: "research_methodologist",
  prompt: `Question prompt ${id}`, why_chosen: { expected_value: 1.23, alternatives: [] }, answer: null, evaluation_status: "awaiting_answer",
  outcome: null, addressed_points: null, feedback: null, acknowledged_limitation: null, mastery_before: null, mastery_after: null, error_code: null,
  ...overrides,
});

const SESSION = (overrides: Record<string, unknown> = {}) => ({
  session_id: 5, set_id: 4, status: "active", current_turn: TURN(1), turns: [TURN(1)], mastery: { methodology: 0.3 },
  turns_used: 1, max_turns: 10, notices: [], created_at: "2026-11-21T10:00:00Z", finished_at: null, ...overrides,
});

const VOICE_OFF = {
  enabled: false, speech: { available: false, reason: "Voice is switched off on this server." },
  transcription: { available: false, reason: "Voice is switched off on this server." }, language: "en",
  max_seconds: 180, max_bytes: 10485760, accepted_types: ["audio/webm"], local_only: true,
};

const vivaRoutes = (extra: Record<string, unknown> = {}) =>
  documentRoutes({
    "GET /documents/7/questions?include_candidates=true": ok(QUESTIONS),
    "GET /voice/status": ok(VOICE_OFF),
    ...(extra as Record<string, never>),
  });

describe("defence sessions", () => {
  it("starts a session and opens it", async () => {
    const api = mockApi(
      vivaRoutes({
        "GET /documents/7/viva/sessions": ok([]),
        "POST /documents/7/viva/sessions": ok(SESSION(), 201),
        "GET /documents/7/viva/sessions/5": ok(SESSION()),
      }),
    );
    renderApp("/documents/7/viva");
    await screen.findByText("No defence sessions yet.");
    await userEvent.click(screen.getByRole("button", { name: /Number of questions/ }));
    await userEvent.click(screen.getByRole("option", { name: "Up to 5" }));
    expect(screen.getByRole("button", { name: /Number of questions/ })).toHaveTextContent("Up to 5");
    await userEvent.click(screen.getByRole("button", { name: "Start defence" }));
    expect(await screen.findByRole("heading", { name: "Question prompt 1" })).toBeInTheDocument();
    expect(api.calls.find((c) => c.method === "POST" && c.path === "/documents/7/viva/sessions")!.body).toEqual({ max_turns: 5 });
  });

  it("offers to resume an open session instead of starting another", async () => {
    mockApi(vivaRoutes({ "GET /documents/7/viva/sessions": ok([{ session_id: 5, status: "active", turns_used: 2, created_at: "2026-11-21T10:00:00Z", finished_at: null }]) }));
    renderApp("/documents/7/viva");
    expect(await screen.findByRole("link", { name: "Continue" })).toHaveAttribute("href", "/documents/7/viva/5");
    expect(screen.queryByRole("button", { name: "Start defence" })).toBeNull();
  });

  it("lists sessions as Session 1, 2 … with a Report or Continue button and nothing else", async () => {
    mockApi(vivaRoutes({ "GET /documents/7/viva/sessions": ok([
      { session_id: 9, status: "ended_by_student", turns_used: 2, created_at: "2026-12-01T10:00:00Z", finished_at: "2026-12-01T10:10:00Z" },
      { session_id: 4, status: "completed", turns_used: 10, created_at: "2026-11-21T10:00:00Z", finished_at: "2026-11-21T11:00:00Z" },
    ]) }));
    renderApp("/documents/7/viva");
    expect(await screen.findByText("Session 2")).toBeInTheDocument();               // newest first, numbered oldest = 1
    const rows = screen.getAllByRole("listitem").filter((li) => /^Session \d/.test(li.textContent ?? ""));
    expect(rows.map((r) => r.textContent)).toEqual(["Session 2Report", "Session 1Report"]);
    expect(screen.getAllByRole("link", { name: "Report" })[1]).toHaveAttribute("href", "/documents/7/viva/4/report");
    expect(screen.queryByText(/Ended early|questions asked|Session started/)).toBeNull();
    expect(screen.getByRole("link", { name: "Back to Overview" })).toHaveAttribute("href", "/documents/7");   // one level up
  });

  it("explains when there are no questions to defend against", async () => {
    mockApi(
      vivaRoutes({
        "GET /documents/7/viva/sessions": ok([]),
        "POST /documents/7/viva/sessions": fail(409, "QUESTIONS_REQUIRED", "Generate viva questions first."),
      }),
    );
    renderApp("/documents/7/viva");
    await userEvent.click(await screen.findByRole("button", { name: "Start defence" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Generate viva questions first");
  });

  it("submits an answer once, shows assessment progress and then the feedback and next question", async () => {
    const evaluated = TURN(1, { answer: "Because randomisation was impossible.", evaluation_status: "evaluated", outcome: "partial", feedback: "You named the threat but not a mitigation.", mastery_before: 0.3, mastery_after: 0.36 });
    const api = mockApi(
      vivaRoutes({
        "GET /documents/7/viva/sessions/5": [
          ok(SESSION()),
          ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "x", evaluation_status: "running" }) })),
          ok(SESSION({ current_turn: TURN(2, { kind: "follow_up", prompt: "What would a control group change?" }), turns: [evaluated, TURN(2, { kind: "follow_up", prompt: "What would a control group change?" })], turns_used: 2 })),
        ],
        "POST /documents/7/viva/sessions/5/answers": ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "x", evaluation_status: "queued" }) }), 202),
      }),
    );
    renderApp("/documents/7/viva/5");
    expect(await screen.findByRole("heading", { name: "Question prompt 1" })).toBeInTheDocument();
    const card = screen.getByRole("region", { name: "Question prompt 1" });
    expect(within(card).queryByText("Research Methodologist")).toBeNull(); // the examiner is shown in the panel, not the card
    expect(screen.getByRole("listitem", { current: true })).toHaveTextContent("Prof. Eleanor Hart"); // active on the call (name only)
    await userEvent.click(screen.getByText("Show the part of your thesis this is about"));
    expect(screen.getByText("The study used a quasi-experimental design.")).toBeVisible();
    await userEvent.type(screen.getByLabelText("Your answer"), "  Because randomisation was impossible.  ");
    const submit = screen.getByRole("button", { name: "Submit answer" });
    await userEvent.dblClick(submit); // a double click must not submit twice
    expect(await screen.findByText("Next professor's turn")).toBeInTheDocument(); // like a call: the professor thinks
    expect(await screen.findByRole("heading", { name: "What would a control group change?" })).toBeInTheDocument();
    expect(screen.queryByText("Follow-up question · Methodology")).toBeNull();          // no meta line above the question
    expect(screen.getAllByText("Partly there").length).toBeGreaterThan(0);
    expect(screen.getAllByText("You named the threat but not a mitigation.").length).toBeGreaterThan(0);
    expect(api.count("POST /documents/7/viva/sessions/5/answers")).toBe(1);
    expect(api.calls.find((c) => c.method === "POST")!.body).toEqual({ turn_id: 1, answer: "Because randomisation was impossible." });
    expect(document.body.textContent).not.toMatch(/1\.23|0\.36|expected_value/); // no internal numbers
  });

  it("keeps the answer for resubmission when its assessment failed", async () => {
    mockApi(vivaRoutes({ "GET /documents/7/viva/sessions/5": ok(SESSION({ current_turn: TURN(1, { answer: "My earlier answer.", evaluation_status: "failed", error_code: "ai_invalid_output" }) })) }));
    renderApp("/documents/7/viva/5");
    expect(await screen.findByText(/couldn't check your answer/)).toBeInTheDocument();
    expect(screen.getByLabelText("Your answer")).toHaveValue("My earlier answer.");
    expect(screen.getByRole("button", { name: "Submit answer" })).toBeEnabled();
    expect(document.body.textContent).not.toContain("ai_invalid_output");
  });

  it("asks the student to shorten an answer that is too long for the AI model (CP14)", async () => {
    mockApi(vivaRoutes({ "GET /documents/7/viva/sessions/5": ok(SESSION({ current_turn: TURN(1, { answer: "A very long answer.", evaluation_status: "failed", error_code: "answer_too_long" }) })) }));
    renderApp("/documents/7/viva/5");
    expect(await screen.findByText(/too long for the AI model/)).toBeInTheDocument();
    expect(screen.getByLabelText("Your answer")).toHaveValue("A very long answer.");
    expect(screen.getByRole("button", { name: "Submit answer" })).toBeEnabled();
    expect(document.body.textContent).not.toContain("answer_too_long");
  });

  it.each([
    ["ai_model_unavailable", /AI model this server is configured to use is not available/],
    ["ai_provider_unreachable", /could not reach its AI service/],
  ])("explains a %s assessment failure without the raw code (CP14)", async (code, text) => {
    mockApi(vivaRoutes({ "GET /documents/7/viva/sessions/5": ok(SESSION({ current_turn: TURN(1, { answer: "My answer.", evaluation_status: "failed", error_code: code }) })) }));
    renderApp("/documents/7/viva/5");
    expect(await screen.findByText(text)).toBeInTheDocument();
    expect(screen.getByLabelText("Your answer")).toHaveValue("My answer.");
    expect(document.body.textContent).not.toContain(code);
  });

  it("refreshes instead of double-answering when the turn is no longer open", async () => {
    const api = mockApi(
      vivaRoutes({
        "GET /documents/7/viva/sessions/5": [ok(SESSION()), ok(SESSION({ status: "evaluating", current_turn: TURN(1, { answer: "x", evaluation_status: "queued" }) }))],
        "POST /documents/7/viva/sessions/5/answers": fail(409, "VIVA_TURN_NOT_OPEN", "This question is not waiting for an answer."),
      }),
    );
    renderApp("/documents/7/viva/5");
    await userEvent.type(await screen.findByLabelText("Your answer"), "An answer");
    await userEvent.click(screen.getByRole("button", { name: "Submit answer" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("not waiting for an answer");
    await waitFor(() => expect(api.count("GET /documents/7/viva/sessions/5")).toBeGreaterThan(1));
  });

  it("keeps the draft and reports a network failure", async () => {
    mockApi(
      vivaRoutes({
        "GET /documents/7/viva/sessions/5": ok(SESSION()),
        "POST /documents/7/viva/sessions/5/answers": () => {
          throw new TypeError("Failed to fetch");
        },
      }),
    );
    renderApp("/documents/7/viva/5");
    await userEvent.type(await screen.findByLabelText("Your answer"), "Draft that must survive");
    await userEvent.click(screen.getByRole("button", { name: "Submit answer" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not reach the ThesisGuard server");
    expect(screen.getByLabelText("Your answer")).toHaveValue("Draft that must survive");
  });

  it("shows skipped questions honestly and links to the report when finished", async () => {
    mockApi(
      vivaRoutes({
        "GET /documents/7/viva/sessions/5": ok(SESSION({
          status: "completed", current_turn: null, finished_at: "2026-11-21T11:00:00Z",
          turns: [TURN(1, { answer: "An answer", evaluation_status: "skipped_invalid" })],
        })),
      }),
    );
    renderApp("/documents/7/viva/5");
    expect(await screen.findByText("Session complete")).toBeInTheDocument();
    expect(screen.getByText(/Skipped: the part of your thesis this question was based on has changed/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "View your readiness report" })).toHaveAttribute("href", "/documents/7/viva/5/report");
  });

  it("hanging up ends the session only after confirmation, then opens the report", async () => {
    const api = mockApi(
      vivaRoutes({
        "GET /documents/7/viva/sessions/5": ok(SESSION()),
        "POST /documents/7/viva/sessions/5/end": ok(SESSION({ status: "ended_by_student", current_turn: null, finished_at: "2026-11-21T11:00:00Z" })),
        "GET /documents/7/viva/sessions/5/report": ok(REPORT),
      }),
    );
    renderApp("/documents/7/viva/5");
    await userEvent.click(await screen.findByRole("button", { name: "End session" }));   // the red hang-up button
    expect(api.count("POST /documents/7/viva/sessions/5/end")).toBe(0);
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("button", { name: "Yes, end it" })).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "End session" }));
    await userEvent.click(screen.getByRole("button", { name: "Yes, end it" }));
    await waitFor(() => expect(api.count("POST /documents/7/viva/sessions/5/end")).toBe(1));
    expect(await screen.findByText("46%")).toBeInTheDocument();                        // the readiness report
  });
});

const REPORT = {
  session_id: 5,
  status: "completed",
  report: {
    readiness_score: 0.4625, readiness_band: "developing", aspects_assessed: 1, aspects_total: 2,
    aspects: [
      { aspect: "methodology", mastery: 0.685, assessed: true, answers: 2, outcomes: { strong: 1, partial: 1, weak: 0 }, band: "developing" },
      { aspect: "results", mastery: 0.3, assessed: false, answers: 0, outcomes: { strong: 0, partial: 0, weak: 0 }, band: "not_assessed" },
    ],
    strengths: [], weaknesses: [], not_assessed: ["results"],
    study_areas: [{ aspect: "methodology", mastery: 0.685, missed_points: ["Justifies the choice"] }],
    answers_evaluated: 5, readiness_available: true, min_answers_for_readiness: 5, calibrated: false,
    calibration_notice: "These estimates are NOT calibrated.",
    parameters: { bkt: { version: 1, slip: 0.1 }, utility: {}, depth: 2 },
  },
};

describe("readiness report", () => {
  it("shows no number until at least 5 answers were assessed", async () => {
    mockApi(documentRoutes({ "GET /documents/7/viva/sessions/5/report": ok({ ...REPORT, report: { ...REPORT.report, answers_evaluated: 1, readiness_available: false, readiness_score: 0, readiness_band: "not_enough_answers" } }) }));
    renderApp("/documents/7/viva/5/report");
    expect(await screen.findByText("Answer at least 5 questions to see your readiness")).toBeInTheDocument();
    expect(screen.queryByText("0%")).toBeNull();
    expect(screen.getByText("Too early to tell")).toBeInTheDocument();
  });

  it("shows the estimate, assessed and unassessed aspects and study areas, without the caveat box", async () => {
    mockApi(documentRoutes({ "GET /documents/7/viva/sessions/5/report": ok(REPORT) }));
    renderApp("/documents/7/viva/5/report");
    expect(await screen.findByText("46%")).toBeInTheDocument();
    expect(screen.queryByText(/does not predict the result of your defence/)).toBeNull();
    expect(screen.queryByText("These estimates are NOT calibrated.")).toBeNull();     // caveat box removed (2026-11-29)
    expect(screen.queryByText("An estimate, not a verdict")).toBeNull();
    expect(screen.getByText(/1 of 2 research aspects assessed/)).toBeInTheDocument();
    expect(screen.queryByText(/Back to the session/)).toBeNull();                       // one round back arrow only
    expect(screen.getByRole("link", { name: "Back to the Defence Room" })).toHaveAttribute("href", "/documents/7/viva");
    expect(screen.getByText(/Defence readiness \(rough estimate\)/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Based on your answers so far. Not a prediction of your real result." })).toHaveAttribute("title");
    expect(screen.queryByText(/a strong answer counts fully/)).toBeNull();           // no rules paragraph
    const results = screen.getByText("Results and interpretation").closest("li")!;
    expect(within(results).getByText("Not assessed in this session.")).toBeInTheDocument();
    expect(screen.getByText("Justifies the choice")).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/slip|depth|version/);
  });

  it("has an honest empty state when nothing was assessed", async () => {
    mockApi(documentRoutes({ "GET /documents/7/viva/sessions/5/report": ok({ ...REPORT, report: { ...REPORT.report, answers_evaluated: 0, aspects_assessed: 0, readiness_band: "not_assessed", study_areas: [] } }) }));
    renderApp("/documents/7/viva/5/report");
    expect(await screen.findByText("No answers were assessed in this session")).toBeInTheDocument();
    expect(screen.queryByText("46%")).toBeNull();
  });

  it("reports a session that isn't the student's", async () => {
    mockApi(documentRoutes({ "GET /documents/7/viva/sessions/5/report": fail(404, "VIVA_SESSION_NOT_FOUND", "Viva session not found.") }));
    renderApp("/documents/7/viva/5/report");
    expect(await screen.findByRole("alert")).toHaveTextContent("doesn't exist, or it isn't yours");
  });
});

describe("friendly AI error messages (CP14)", () => {
  it.each([
    ["AI_MODEL_UNAVAILABLE", 503, /AI model this server is configured to use is not available/],
    ["AI_PROVIDER_UNREACHABLE", 502, /could not reach its AI service/],
  ])("maps %s to an actionable sentence", async (code, status, text) => {
    const { ApiError } = await import("../api/client");
    const { friendlyError } = await import("../lib/errors");
    const message = friendlyError(new ApiError(status, code, "backend message"));
    expect(message).toMatch(text);
    expect(message).not.toMatch(/ollama|qwen|pull|404/i);
  });
});

describe("number-of-questions dropdown", () => {
  it("works with the keyboard and closes on Escape", async () => {
    mockApi(documentRoutes({ "GET /documents/7/viva/sessions": ok([]) }));
    renderApp("/documents/7/viva");
    const button = await screen.findByRole("button", { name: /Number of questions/ });
    expect(button).toHaveTextContent("Up to 10");
    button.focus();
    await userEvent.keyboard("{ArrowDown}");                  // opens on the current choice
    expect(screen.getByRole("listbox")).toBeInTheDocument();
    await userEvent.keyboard("{ArrowDown}{Enter}");
    expect(button).toHaveTextContent("Up to 15");
    expect(screen.queryByRole("listbox")).toBeNull();
    await userEvent.keyboard("{ArrowDown}{Escape}");
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(button).toHaveTextContent("Up to 15");
  });
});
