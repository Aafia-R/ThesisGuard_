import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { documentRoutes, fail, mockApi, ok, renderApp } from "./helpers";

const METHODOLOGY = {
  aspect: "methodology",
  label: "Methodology",
  model_key: "provider/secret-model-name",
  analysed_at: "2026-11-21T09:00:00Z",
  structure_changed_since: false,
  coverage: { context_estimate_tokens: 1234 },
  items: [
    {
      kind: "research_design",
      statement: "The study uses a quasi-experimental pre-test and post-test design.",
      status: "stated",
      reasoning: null,
      model_confidence: "high",
      evidence: [
        { page_number: 6, page_label: "6", start_offset: 0, end_offset: 10, quote: "The study used a quasi-experimental design.", section_label: "3 Methodology", match: "exact", role: "support", location_valid: true },
        { page_number: 7, page_label: "7", start_offset: 0, end_offset: 10, quote: null, section_label: null, match: "exact", role: "support", location_valid: false },
      ],
    },
  ],
};

const EMPTY_ANALYSIS = { document_id: 7, aspects: [], latest_attempts: [] };
const JOB = (status: string, done: number) => ({
  job_id: 11, status, aspects: ["methodology", "results"], aspects_done: done, error_code: null,
  created_at: "2026-11-21T09:00:00Z", started_at: null, finished_at: null, lease_expired: false, runs: [],
});

// The Analysis and Questions pages were removed (2026-11-29): the Overview prepares the viva in one step.
const SET = (status: string, done: string[] = []) => ({
  set_id: 4, job_id: 12, status, aspects: ["methodology", "results"], aspects_done: done, use_literature: true,
  current_content: true, csp: { version: 2 }, coverage: {}, relaxed: [], notices: [], selected_count: 2, attempts: 1,
  error_code: null, created_at: "2026-11-21T09:00:00Z", finished_at: null,
});
const NO_QUESTIONS = { question_set: null, questions: [], notice: "" };
const READY_QUESTIONS = {
  question_set: { ...SET("succeeded", ["methodology", "results"]) },
  questions: [{ question_id: 1 }, { question_id: 2 }],
  notice: "",
};

describe("overview: prepare your viva", () => {
  it("reads the thesis, then prepares the questions automatically, then offers the viva", async () => {
    const api = mockApi(
      documentRoutes({
        "GET /documents/7/analysis": [ok(EMPTY_ANALYSIS), ok({ document_id: 7, aspects: [METHODOLOGY], latest_attempts: [] })],
        "POST /documents/7/analysis": ok(JOB("queued", 0), 202),
        "GET /documents/7/analysis/jobs/11": [ok(JOB("running", 1)), ok(JOB("succeeded", 2))],
        "GET /documents/7/questions": [ok(NO_QUESTIONS), ok(READY_QUESTIONS)],
        "POST /documents/7/questions": ok(SET("queued"), 202),
        "GET /documents/7/questions/sets/4": [ok(SET("running", ["methodology"])), ok(SET("succeeded", ["methodology", "results"]))],
        "GET /documents/7/viva/sessions": ok([]),
      }),
    );
    renderApp("/documents/7");
    await userEvent.click(await screen.findByRole("button", { name: "Prepare defence" }));
    expect(await screen.findByText("Reading your thesis…")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Preparing…" })).toBeDisabled();        // no second start
    expect(await screen.findByText("Preparing examiner questions…")).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: "Start defence" })).toHaveAttribute("href", "/documents/7/viva");
    expect(screen.queryByText(/This runs in the background|Optional: find related papers/)).toBeNull();   // no helper clutter
    expect(api.count("POST /documents/7/analysis")).toBe(1);
    expect(api.count("POST /documents/7/questions")).toBe(1);
    expect(api.calls.find((c) => c.method === "POST" && c.path === "/documents/7/questions")!.body).toEqual({ use_literature: true });
    expect(sessionStorage.getItem("thesisguard.analysisJob.7")).toBeNull();          // forgotten once finished
    expect(sessionStorage.getItem("thesisguard.questionSet.7")).toBeNull();
  });

  it("only prepares questions when the thesis was already read, and can refresh them", async () => {
    const api = mockApi(
      documentRoutes({
        "GET /documents/7/analysis": ok({ document_id: 7, aspects: [METHODOLOGY], latest_attempts: [] }),
        "GET /documents/7/questions": [ok(READY_QUESTIONS)],
        "POST /documents/7/questions": ok(SET("queued"), 202),
        "GET /documents/7/questions/sets/4": ok(SET("succeeded", ["methodology", "results"])),
        "GET /documents/7/viva/sessions": ok([]),
      }),
    );
    renderApp("/documents/7");
    await userEvent.click(await screen.findByRole("button", { name: "Refresh questions" }));
    await waitFor(() => expect(api.count("POST /documents/7/questions")).toBe(1));
    expect(api.count("POST /documents/7/analysis")).toBe(0);
  });

  it("explains when AI is switched off", async () => {
    mockApi(
      documentRoutes({
        "GET /documents/7/analysis": ok(EMPTY_ANALYSIS),
        "GET /documents/7/questions": ok(NO_QUESTIONS),
        "GET /documents/7/viva/sessions": ok([]),
        "POST /documents/7/analysis": fail(503, "AI_DISABLED", "AI is disabled."),
      }),
    );
    renderApp("/documents/7");
    await userEvent.click(await screen.findByRole("button", { name: "Prepare defence" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("AI features are switched off");
  });

  it("explains a consent refusal from a server that requires consent", async () => {
    mockApi(
      documentRoutes({
        "GET /documents/7/analysis": ok(EMPTY_ANALYSIS),
        "GET /documents/7/questions": ok(NO_QUESTIONS),
        "GET /documents/7/viva/sessions": ok([]),
        "POST /documents/7/analysis": fail(403, "DATA_POLICY_CONSENT_REQUIRED", "Consent required."),
      }),
    );
    renderApp("/documents/7");
    await userEvent.click(await screen.findByRole("button", { name: "Prepare defence" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("REQUIRE_AI_CONSENT=true");
  });

  it("offers to re-index when the index is out of date", async () => {
    const api = mockApi(
      documentRoutes({
        "GET /documents/7/analysis": ok(EMPTY_ANALYSIS),
        "GET /documents/7/questions": ok(NO_QUESTIONS),
        "GET /documents/7/viva/sessions": ok([]),
        "POST /documents/7/analysis": fail(409, "RETRIEVAL_INDEX_UNAVAILABLE", "Index out of date."),
        "POST /documents/7/index": ok({}),
      }),
    );
    renderApp("/documents/7");
    await userEvent.click(await screen.findByRole("button", { name: "Prepare defence" }));
    await userEvent.click(await screen.findByRole("button", { name: "Re-index my thesis" }));
    await waitFor(() => expect(api.count("POST /documents/7/index")).toBe(1));
  });

  it("has no Analysis or Questions tabs, and their old addresses open the overview", async () => {
    mockApi(documentRoutes({ "GET /documents/7/analysis": ok(EMPTY_ANALYSIS), "GET /documents/7/questions": ok(NO_QUESTIONS),
                             "GET /documents/7/viva/sessions": ok([]) }));
    renderApp("/documents/7/questions");
    expect(await screen.findByRole("button", { name: "Prepare defence" })).toBeInTheDocument();
    const tabs = screen.getByRole("navigation", { name: "Thesis sections" });
    expect(within(tabs).getAllByRole("link").map((l) => l.textContent)).toEqual(["Overview", "Literature", "Defence Room"]);
    // No consent page: the account menu only lists the theses.
    const account = screen.getByRole("navigation", { name: "Account" });
    expect(within(account).getAllByRole("link").map((l) => l.textContent)).toEqual(["My theses"]);
  });
});

const PLAN = {
  queries: [
    { aspect: "methodology", query: "rehearsal viva confidence", terms: ["rehearsal", "viva", "confidence"] },
    { aspect: "results", query: "doctoral defence anxiety", terms: ["doctoral", "defence", "anxiety"] },
  ],
  sources: ["openalex", "crossref"],
  warning: "Search terms can reveal your research topic to OpenAlex and Crossref.",
  acknowledgement_required: true,
};
const SEARCH = (status: string) => ({
  search_id: 3, job_id: 9, status, queries: ["rehearsal viva confidence"], sources: ["openalex"], works_found: status === "succeeded" ? 2 : 0,
  requests_made: 4, attempts: 1, error_code: null, approved_at: "2026-11-21T09:00:00Z", finished_at: null,
});
const WORKS = [
  { work_id: 1, title: "Rehearsal and viva confidence", authors: ["A. Author"], year: 2021, venue: "Journal of Viva Studies", work_type: "article", doi: "10.1000/abc", url: null, openalex_id: "W1", verification: "crossref_verified", retracted: false, usable_as_evidence: true, sources: ["openalex"], abstract_excerpt: "<script>alert(1)</script> Rehearsal helps.", abstract_truncated: true, abstract_source: "openalex", found_by: [], first_retrieved_at: "", last_retrieved_at: "" },
  { work_id: 2, title: "A retracted study", authors: [], year: 2019, venue: null, work_type: null, doi: null, url: "javascript:alert(1)", openalex_id: "W2", verification: "crossref_verified", retracted: true, usable_as_evidence: false, sources: ["openalex"], abstract_excerpt: null, abstract_truncated: false, abstract_source: null, found_by: [], first_retrieved_at: "", last_retrieved_at: "" },
];

describe("relevant papers", () => {
  it("searches the planned keywords in both services by itself, once, with no button or consent step", async () => {
    const api = mockApi(
      documentRoutes({
        "GET /documents/7/literature": [ok({ searches: [], works: [] }), ok({ searches: [SEARCH("running")], works: [] }), ok({ searches: [SEARCH("succeeded")], works: WORKS })],
        "POST /documents/7/literature/plan": ok(PLAN),
        "POST /documents/7/literature/searches": ok(SEARCH("queued"), 202),
      }),
    );
    renderApp("/documents/7/literature");
    expect(await screen.findByRole("heading", { name: "Relevant Papers", level: 1 })).toBeInTheDocument();
    expect(screen.queryByText("Relevant Papers to Your Thesis/FYP")).toBeNull();          // one title only
    expect(screen.getByRole("link", { name: "Back to Overview" })).toHaveAttribute("href", "/documents/7");
    await waitFor(() => expect(api.count("POST /documents/7/literature/searches")).toBe(1));
    const sent = api.calls.find((c) => c.path === "/documents/7/literature/searches")!.body;
    expect(sent).toEqual({ queries: ["rehearsal viva confidence", "doctoral defence anxiety"], sources: ["openalex", "crossref"] });
    expect(await screen.findByText("Rehearsal and viva confidence")).toBeInTheDocument();
    expect(screen.queryByText(/“rehearsal viva confidence”/)).toBeNull();                 // no search history, only papers
    expect(screen.queryByText(/works found/)).toBeNull();
    expect(screen.queryByText(/Before you approve|Approve and search/)).toBeNull();          // no approval panel
    expect(screen.queryByRole("button", { name: "Find related papers" })).toBeNull();        // the old block is gone
    expect(screen.queryByRole("heading", { name: "Find related literature" })).toBeNull();
    expect(api.count("POST /documents/7/literature/plan")).toBe(1);                          // started only once
  });

  it("does not search by itself when papers exist, and lists each paper once", async () => {
    const api = mockApi(
      documentRoutes({
        "GET /documents/7/literature": ok({ searches: [SEARCH("succeeded"), SEARCH("succeeded")], works: [...WORKS, { ...WORKS[0], work_id: 9 }] }),
      }),
    );
    renderApp("/documents/7/literature");
    await screen.findByText("Rehearsal and viva confidence");
    expect(screen.getAllByText("Rehearsal and viva confidence")).toHaveLength(1);       // the same paper appears once
    expect(api.count("POST /documents/7/literature/plan")).toBe(0);
    expect(screen.queryByRole("button", { name: /Find new papers|Delete literature/ })).toBeNull();
    expect(screen.queryByRole("checkbox")).toBeNull();
  });

  it("Search again clears the old papers and runs a fresh search", async () => {
    const api = mockApi(
      documentRoutes({
        "GET /documents/7/literature": [ok({ searches: [SEARCH("succeeded")], works: WORKS }), ok({ searches: [SEARCH("running")], works: [] }), ok({ searches: [SEARCH("succeeded")], works: WORKS })],
        "DELETE /documents/7/literature": ok({ works_deleted: 2 }),
        "POST /documents/7/literature/plan": ok(PLAN),
        "POST /documents/7/literature/searches": ok(SEARCH("queued"), 202),
      }),
    );
    renderApp("/documents/7/literature");
    await screen.findByText("Rehearsal and viva confidence");
    expect(api.count("POST /documents/7/literature/plan")).toBe(0);
    screen.getByRole("button", { name: "Search again" }).click();
    await waitFor(() => expect(api.count("POST /documents/7/literature/searches")).toBe(1));
    expect(api.count("DELETE /documents/7/literature")).toBe(1);
    const order = api.calls.map((c) => `${c.method} ${c.path}`);
    expect(order.indexOf("DELETE /documents/7/literature")).toBeLessThan(order.indexOf("POST /documents/7/literature/plan"));
  });

  it("renders external literature safely: plain text, no unsafe links, retracted works flagged", async () => {
    mockApi(documentRoutes({ "GET /documents/7/literature": ok({ searches: [SEARCH("succeeded")], works: WORKS }) }));
    renderApp("/documents/7/literature");
    const link = await screen.findByRole("link", { name: "Rehearsal and viva confidence" });
    expect(link).toHaveAttribute("href", "https://doi.org/10.1000/abc");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(screen.queryByRole("link", { name: "A retracted study" })).toBeNull(); // javascript: URL never rendered
    expect(screen.getByText("Retracted — not used")).toBeInTheDocument();
    expect(screen.queryByText(/Details verified|not verified/)).toBeNull();          // no verification flags
    expect(screen.queryByText(/Rehearsal helps/)).toBeNull();                       // no abstracts, only title + one line
    expect(screen.getByText("A. Author · 2021 · Journal of Viva Studies")).toBeInTheDocument();
    expect(document.querySelector("script")).toBeNull();
  });

  it("explains when the analysis is missing", async () => {
    mockApi(
      documentRoutes({
        "GET /documents/7/literature": ok({ searches: [], works: [] }),
        "POST /documents/7/literature/plan": [
          fail(409, "ANALYSIS_REQUIRED", "Analyse the thesis first: search terms are planned from the current analysis."),
        ],
      }),
    );
    renderApp("/documents/7/literature");
    // The automatic first search explains the problem instead of retrying.
    expect(await screen.findByRole("alert")).toHaveTextContent("Analyse the thesis first");
  });
});
