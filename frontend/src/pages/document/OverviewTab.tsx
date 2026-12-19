import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ApiError } from "../../api/client";
import { api } from "../../api/endpoints";
import type { JobView, QuestionSetView, QuestionsView, SessionSummary } from "../../api/types";
import { Alert, Section, Spinner } from "../../components/ui";
import { ConfirmButton } from "../../components/ConfirmButton";
import { friendlyError } from "../../lib/errors";
import { jobMemory } from "../../lib/jobMemory";
import { usePolling } from "../../lib/usePolling";
import { useDocument } from "./DocumentLayout";

const ACTIVE = new Set(["queued", "running"]);

const SET_ERRORS: Record<string, string> = {
  no_valid_question: "No usable question could be prepared from your thesis. Try “Prepare again”.",
  content_changed: "Your thesis changed while questions were being prepared. Please prepare again.",
  selection_budget_exceeded: "The questions could not be finalised in time. Please try again.",
  repeatedly_interrupted: "Preparation was interrupted several times. Please try again.",
};

type Phase = { kind: "idle" } | { kind: "analysing"; job: JobView | null } | { kind: "questioning"; set: QuestionSetView | null };

interface Status {
  analysed: number;
  questions: QuestionsView | null;
  sessions: SessionSummary[];
}

/**
 * The thesis overview, and the ONE place where a viva is prepared.
 *
 * "Prepare defence" runs the existing backend steps in order: thesis analysis
 * (all research aspects), then examiner questions (using any papers found on the
 * Literature tab). Both are background jobs; their ids are remembered for the
 * tab (jobMemory), so a reload resumes watching them. The student never has to
 * open separate Analysis or Questions pages.
 */
export function OverviewTab() {
  const { document, reload } = useDocument();
  const navigate = useNavigate();
  const ready = document.processing_status === "completed";
  const [status, setStatus] = useState<Status | null>(null);
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [needsIndex, setNeedsIndex] = useState(false);

  const loadStatus = useCallback(async () => {
    // Each part is optional: a failure (e.g. AI switched off) just leaves it empty.
    const [analysis, questions, sessions] = await Promise.allSettled([
      api.getAnalysis(document.id),
      api.getQuestions(document.id),
      api.listSessions(document.id),
    ]);
    setStatus({
      analysed: analysis.status === "fulfilled" ? analysis.value.aspects.length : 0,
      questions: questions.status === "fulfilled" ? questions.value : null,
      sessions: sessions.status === "fulfilled" ? sessions.value : [],
    });
  }, [document.id]);

  // --- the two background steps --------------------------------------------------------------------------

  const startQuestions = useCallback(async () => {
    try {
      const created = await api.generateQuestions(document.id, true);
      jobMemory.set("questionSet", document.id, created.set_id);
      setPhase({ kind: "questioning", set: created });
    } catch (caught) {
      setError(friendlyError(caught));
      setPhase({ kind: "idle" });
    }
  }, [document.id]);

  const watchAnalysis = useCallback(async () => {
    const jobId = jobMemory.get("analysisJob", document.id);
    if (!jobId) return;
    try {
      const job = await api.getAnalysisJob(document.id, jobId);
      if (ACTIVE.has(job.status)) {
        setPhase({ kind: "analysing", job });
        return;
      }
      jobMemory.clear("analysisJob", document.id);
      const analysis = await api.getAnalysis(document.id);
      if (!analysis.aspects.length) {
        setError("Your thesis could not be analysed this time. Please try again in a minute.");
        setPhase({ kind: "idle" });
        await loadStatus();
        return;
      }
      await startQuestions(); // next step, automatically
    } catch (caught) {
      jobMemory.clear("analysisJob", document.id);
      setError(friendlyError(caught));
      setPhase({ kind: "idle" });
    }
  }, [document.id, loadStatus, startQuestions]);

  const watchQuestions = useCallback(async () => {
    const setId = jobMemory.get("questionSet", document.id);
    if (!setId) return;
    try {
      const set = await api.getQuestionSet(document.id, setId);
      if (ACTIVE.has(set.status)) {
        setPhase({ kind: "questioning", set });
        return;
      }
      jobMemory.clear("questionSet", document.id);
      if (set.status === "failed") setError(SET_ERRORS[set.error_code ?? ""] ?? "Questions could not be prepared. Please try again.");
      setPhase({ kind: "idle" });
      await loadStatus();
    } catch (caught) {
      jobMemory.clear("questionSet", document.id);
      setError(friendlyError(caught));
      setPhase({ kind: "idle" });
    }
  }, [document.id, loadStatus]);

  useEffect(() => {
    if (!ready) return;
    void loadStatus();
    // resume watching a preparation that was running when the page was left
    if (jobMemory.get("analysisJob", document.id)) {
      setPhase({ kind: "analysing", job: null });
      void watchAnalysis();
    } else if (jobMemory.get("questionSet", document.id)) {
      setPhase({ kind: "questioning", set: null });
      void watchQuestions();
    }
  }, [document.id, ready, loadStatus, watchAnalysis, watchQuestions]);

  usePolling(phase.kind === "analysing", watchAnalysis, 3000);
  usePolling(phase.kind === "questioning", watchQuestions, 3000);

  const prepare = async (rereadThesis: boolean) => {
    if (phase.kind !== "idle") return;
    setError(null);
    setNeedsIndex(false);
    if (!rereadThesis && status?.analysed) {
      setPhase({ kind: "questioning", set: null });
      await startQuestions();
      return;
    }
    setPhase({ kind: "analysing", job: null });
    try {
      const job = await api.startAnalysis(document.id);
      jobMemory.set("analysisJob", document.id, job.job_id);
      setPhase({ kind: "analysing", job });
    } catch (caught) {
      if (caught instanceof ApiError && caught.code === "RETRIEVAL_INDEX_UNAVAILABLE") setNeedsIndex(true);
      setError(friendlyError(caught));
      setPhase({ kind: "idle" });
    }
  };

  const reindex = async () => {
    try {
      await api.rebuildIndex(document.id);
      setNeedsIndex(false);
      setError(null);
    } catch (caught) {
      setError(friendlyError(caught));
    }
  };

  // --- processing and deletion (unchanged) ---------------------------------------------------------------

  const process = async () => {
    if (processing) return;
    setProcessing(true);
    setError(null);
    try {
      const result = await api.processDocument(document.id);
      if (result.processing_status === "failed") setError(result.processing_error ?? "Processing failed.");
      await reload();
    } catch (caught) {
      setError(friendlyError(caught));
    } finally {
      setProcessing(false);
    }
  };

  const remove = async () => {
    try {
      await api.deleteDocument(document.id);
      navigate("/", { replace: true });
    } catch (caught) {
      setError(friendlyError(caught));
    }
  };

  const set = status?.questions?.question_set ?? null;
  const questionCount = status?.questions?.questions.length ?? 0;
  const vivaReady = !!set && set.status === "succeeded" && set.current_content && questionCount > 0;
  const openSession = status?.sessions.find((s) => s.status === "active" || s.status === "evaluating") ?? null;
  const busy = phase.kind !== "idle";

  return (
    <div className="stack">
      {!ready && (
        <Section
          title={document.processing_status === "failed" ? "Processing Failed" : "Processing Needed"}
        >
          {document.processing_error && <Alert>{document.processing_error}</Alert>}
          {error && <Alert>{error}</Alert>}
          <button type="button" className="button button--primary" onClick={process} disabled={processing}>
            {processing ? "Processing…" : document.processing_status === "failed" ? "Try processing again" : "Process thesis"}
          </button>
          {processing && <Spinner label="Reading and structuring your thesis… this can take a minute." />}
        </Section>
      )}

      {ready && (
        <Section title="Prepare Your Defence">
          {!status && <Spinner label="Checking your preparation…" />}
          {status && (
            <ol className="steps">
              <Step
                number={1}
                title={phase.kind === "analysing" ? "Reading your thesis…" : "Read your thesis"}
                state={phase.kind === "analysing" ? "running" : status.analysed ? "done" : "next"}
              />
              <Step
                number={2}
                title={phase.kind === "questioning" ? "Preparing examiner questions…" : "Prepare examiner questions"}
                state={phase.kind === "questioning" ? "running" : vivaReady ? "done" : status.analysed ? "next" : "waiting"}
              />
              <Step
                number={3}
                title="Enter the Defence Room"
                state={status.sessions.length ? "done" : vivaReady ? "next" : "waiting"}
              />
            </ol>
          )}

          {error && <Alert>{error}</Alert>}
          {needsIndex && (
            <button type="button" className="button" onClick={reindex}>
              Re-index my thesis
            </button>
          )}

          {status && (
            <div className="button-stack">
              {vivaReady ? (
                <>
                  <Link className="button button--primary" to={openSession ? `viva/${openSession.session_id}` : "viva"}>
                    {openSession ? "Continue defence" : "Start defence"}
                  </Link>
                  <button type="button" className="button" onClick={() => void prepare(false)} disabled={busy}>
                    Refresh questions
                  </button>
                  <button type="button" className="button" onClick={() => void prepare(true)} disabled={busy}>
                    Start over
                  </button>
                </>
              ) : (
                <button type="button" className="button button--primary" onClick={() => void prepare(false)} disabled={busy}>
                  {busy ? "Preparing…" : "Prepare defence"}
                </button>
              )}
            </div>
          )}
        </Section>
      )}

      <div className="row row--end">
        <ConfirmButton label="Delete thesis" question="Delete this thesis and everything prepared from it?" onConfirm={remove} />
      </div>
    </div>
  );
}

function Step({ number, title, state }: { number: number; title: string; state: "done" | "next" | "waiting" | "running" }) {
  return (
    <li className={`steps__item steps__item--${state === "running" ? "next" : state}`}>
      <span className="steps__number" aria-hidden="true">
        {state === "done" ? "✓" : number}
      </span>
      <div className="steps__body">
        <strong className="steps__title">{title}</strong>
      </div>
    </li>
  );
}
