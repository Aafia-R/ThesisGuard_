import { useCallback, useEffect, useReducer, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ApiError } from "../../api/client";
import { api } from "../../api/endpoints";
import type { QuestionView, SessionView, TurnView, VoiceStatus } from "../../api/types";
import { BackButton } from "../../components/BackButton";
import { Alert, Badge, Interpretation, Spinner, ThesisQuote } from "../../components/ui";
import { Icon } from "../../components/Icon";
import { ProfessorPanel } from "../../components/ProfessorPanel";
import { friendlyError } from "../../lib/errors";
import { OUTCOME, aspectLabel, examinerName } from "../../lib/labels";
import { usePolling } from "../../lib/usePolling";
import { PROFESSORS } from "../../voice/professors";
import { IDLE, announce, formatClock, professorActivity, voiceReducer } from "../../voice/machine";
import { RecorderError, recorderSupported, useRecorder } from "../../voice/useRecorder";
import { useBrowserSpeech } from "../../voice/useBrowserSpeech";
import { useSpeech } from "../../voice/useSpeech";
import { useDocument } from "./DocumentLayout";
import { sessionStatus } from "./VivaTab";

const MAX_ANSWER = 4000;
const EVALUATING = new Set(["queued", "running"]);
const SPEAK_KEY = "thesisguard.speakQuestions";
const SPEECH_TIMEOUT_MS = 45_000;
const DEFAULT_ANSWER_SECONDS = 300;
const WARN_SECONDS = 30;
// Submitted when the time runs out with nothing said or typed: assessed as "no answer".
export const NO_ANSWER = "(No answer given in time.)";

const TURN_ERRORS: Record<string, string> = {
  session_ended: "This session was ended before your answer was checked.",
  session_abandoned: "This session was closed after a long period without activity.",
  repeatedly_interrupted: "Checking your answer was interrupted several times.",
  // CP14: the answer is always kept, so each of these can be fixed and resubmitted.
  answer_too_long:
    "Your answer is too long for the AI model on this server. Please shorten it and submit it again.",
  ai_model_unavailable:
    "Your answer couldn't be checked: the AI model this server is configured to use is not available yet. Ask the administrator to install it, then submit again.",
  ai_provider_unreachable:
    "Your answer couldn't be checked: ThesisGuard could not reach its AI service. Please try again in a moment.",
};

const MIC_ERRORS: Record<string, string> = {
  denied: "Microphone access was blocked. Allow it in your browser's site settings, or type this answer below.",
  no_device: "No microphone was found. Connect one, or type this answer below.",
  unsupported: "This browser can't record audio here. Please type this answer below.",
  failed: "Recording didn't work this time. Please try again, or type this answer below.",
};

// The defence session looks like a voice call and is voice-first: the examiner speaks, the student records
// and reviews the transcript. The keyboard button switches to typing instead (also the automatic fallback
// when the microphone or server voice isn't available). Speech comes from an on-device browser voice where one exists, else
// from the optional local server voice (Kokoro, preferred when installed), else a caption only.
type SpeechSource = "checking" | "browser" | "server" | "none";

function turnErrorText(code: string | null): string {
  if (code && TURN_ERRORS[code]) return TURN_ERRORS[code];
  return "We couldn't check your answer this time. Your answer is kept below — you can submit it again.";
}

// A typed (or kept) answer survives a page reload: saved per session and turn in this tab only,
// cleared once the answer is submitted.
const draftKey = (sessionId: number, turnId: number) => `thesisguard.draft.${sessionId}.${turnId}`;

function readDraft(sessionId: number, turnId: number): string {
  try {
    return sessionStorage.getItem(draftKey(sessionId, turnId)) ?? "";
  } catch {
    return "";
  }
}

function writeDraft(sessionId: number, turnId: number, text: string): void {
  try {
    if (text.trim()) sessionStorage.setItem(draftKey(sessionId, turnId), text);
    else sessionStorage.removeItem(draftKey(sessionId, turnId));
  } catch {
    /* storage unavailable: nothing to restore */
  }
}

function readSpeakPreference(): boolean {
  try {
    return sessionStorage.getItem(SPEAK_KEY) !== "off";
  } catch {
    return true;
  }
}

export function VivaSessionPage() {
  const { document } = useDocument();
  const sessionId = Number(useParams().sessionId);
  const [session, setSession] = useState<SessionView | null>(null);
  const [questions, setQuestions] = useState<Map<number, QuestionView>>(new Map());
  const [draft, setDraft] = useState("");
  const [typing, setTyping] = useState(false); // this answer is typed (microphone fallback)
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [voice, setVoice] = useState<VoiceStatus | null>(null);
  // Until the server's voice status is known, nothing is spoken: otherwise the browser's own
  // voice could read the first question before the server voice (the professor's) is known.
  const [voiceChecked, setVoiceChecked] = useState(false);
  const [speakAloud, setSpeakAloud] = useState(readSpeakPreference);
  const [phase, dispatch] = useReducer(voiceReducer, IDLE);
  const draftFor = useRef<number | null>(null);
  const spokenFor = useRef<number | null>(null);
  const lastRecording = useRef<Blob | null>(null);
  const speechRequest = useRef<AbortController | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const answerRef = useRef<HTMLTextAreaElement>(null);
  const navigate = useNavigate();
  const [now, setNow] = useState(() => Date.now());
  // The turn whose question audio has finished: the microphone then opens by itself.
  const [speechEndedFor, setSpeechEndedFor] = useState<number | null>(null);
  // Each answer has a time limit; the countdown starts when the student can answer.
  const [deadline, setDeadline] = useState<{ turnId: number; at: number } | null>(null);
  const autoStartedFor = useRef<number | null>(null);
  const timedOutFor = useRef<number | null>(null);
  const turnIdRef = useRef<number | null>(null);

  const onSpeechEnded = useCallback(() => {
    setSpeechEndedFor(turnIdRef.current);
    dispatch({ type: "SPEAK_DONE" });
  }, []);
  const speech = useSpeech(onSpeechEnded);
  const browserSpeech = useBrowserSpeech(onSpeechEnded);
  const stopRecordingRef = useRef<() => void>(() => undefined);
  const recorder = useRecorder(voice?.max_seconds ?? 180, () => stopRecordingRef.current());

  const load = useCallback(async () => {
    try {
      const current = await api.getSession(document.id, sessionId);
      setSession(current);
      setLoadError(null);
      // A failed evaluation keeps the answer: offer it again for resubmission.
      const turn = current.current_turn;
      if (turn && draftFor.current !== turn.turn_id) {
        draftFor.current = turn.turn_id;
        const kept = turn.evaluation_status === "failed" ? turn.answer ?? "" : readDraft(sessionId, turn.turn_id);
        setDraft(kept);
        setTyping(kept.trim().length > 0 && turn.evaluation_status !== "failed");
        lastRecording.current = null;
        dispatch({ type: "RESET" });
        if (turn.evaluation_status === "awaiting_answer") headingRef.current?.focus();
      }
    } catch (caught) {
      setLoadError(friendlyError(caught));
    }
  }, [document.id, sessionId]);

  useEffect(() => {
    void load();
    // Evidence for the questions (available while they belong to the current question set).
    api
      .getQuestions(document.id, true)
      .then((view) => setQuestions(new Map(view.questions.map((q) => [q.question_id, q]))))
      .catch(() => setQuestions(new Map()));
    api
      .voiceStatus()
      .then(setVoice)
      .catch(() => setVoice(null))
      .finally(() => setVoiceChecked(true));
  }, [document.id, load]);

  const evaluating = session?.status === "evaluating" || (session?.current_turn ? EVALUATING.has(session.current_turn.evaluation_status) : false);
  usePolling(evaluating, load, 2000);

  const turn = session?.current_turn ?? null;
  turnIdRef.current = turn?.turn_id ?? null;
  const finished = session ? session.status === "completed" || session.status === "ended_by_student" : false;
  const canAnswer = !!turn && !finished && (turn.evaluation_status === "awaiting_answer" || turn.evaluation_status === "failed");
  const serverSpeech = !!voice?.speech.available;
  // The local server voice (Kokoro), when installed, sounds clearest: it comes first. Otherwise an
  // on-device browser voice; otherwise the question is a caption only.
  const speechSource: SpeechSource = !voiceChecked
    ? "checking"
    : serverSpeech
    ? "server"
    : browserSpeech.status.kind === "available"
      ? "browser"
      : browserSpeech.status.kind === "checking"
        ? "checking"
        : "none";
  const speechAvailable = speechSource === "browser" || speechSource === "server";
  const transcriptionAvailable = !!voice?.transcription.available && recorderSupported();

  // --- the professor asks: play the stored question of this turn -------------------------------------------

  const speak = useCallback(async () => {
    if (!turn) return;
    speechRequest.current?.abort();
    const controller = new AbortController();
    speechRequest.current = controller;
    dispatch({ type: "SPEAK_REQUEST" });
    if (speechSource === "browser") {
      try {
        const outcome = await browserSpeech.speak(turn.prompt, turn.examiner); // on-device voice, stored prompt
        if (controller.signal.aborted) return;
        dispatch({ type: outcome === "playing" ? "SPEAK_PLAYING" : "SPEAK_BLOCKED" });
      } catch {
        if (!controller.signal.aborted)
          dispatch({ type: "SPEAK_ERROR", message: "The question could not be read aloud this time. The question is shown on screen." });
      }
      return;
    }
    // Never wait forever for audio: after SPEECH_TIMEOUT_MS the question simply stays as text.
    let timedOut = false;
    const timer = window.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, SPEECH_TIMEOUT_MS);
    try {
      const clip = await api.turnSpeech(document.id, sessionId, turn.turn_id, controller.signal);
      window.clearTimeout(timer);
      if (controller.signal.aborted) return;
      const outcome = await speech.play(clip);
      dispatch({ type: outcome === "playing" ? "SPEAK_PLAYING" : "SPEAK_BLOCKED" });
    } catch (caught) {
      window.clearTimeout(timer);
      if (timedOut) {
        dispatch({ type: "SPEAK_ERROR", message: "The question audio took too long, so it's shown as text in the conversation." });
        return;
      }
      if ((caught as Error)?.name === "AbortError") return;
      dispatch({ type: "SPEAK_ERROR", message: `${friendlyError(caught)} The question is shown in the conversation.` });
    }
  }, [document.id, sessionId, turn, speech, speechSource, browserSpeech]);

  const stopSpeaking = useCallback(() => {
    speechRequest.current?.abort();
    speech.stop();
    browserSpeech.stop();
    dispatch({ type: "SPEAK_DONE" });
  }, [speech, browserSpeech]);

  // The student stops the question audio: treat it like the professor finishing.
  const stopQuestion = () => {
    stopSpeaking();
    setSpeechEndedFor(turnIdRef.current);
  };

  useEffect(() => {
    // read each new question aloud once, if voice is on and the student wants it
    if (!turn || !canAnswer || !speechAvailable || !speakAloud) return;
    if (turn.evaluation_status !== "awaiting_answer" || spokenFor.current === turn.turn_id) return;
    spokenFor.current = turn.turn_id;
    void speak();
  }, [turn, canAnswer, speechAvailable, speakAloud, speak]);

  useEffect(() => () => speechRequest.current?.abort(), []);

  // The call timer ticks once a second.
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  // --- the student answers by voice: record, transcribe, review -------------------------------------------

  // --- submit through the EXISTING answer endpoint ---------------------------------------------------------

  const submitText = useCallback(
    async (raw: string) => {
      const text = raw.trim().slice(0, MAX_ANSWER);
      if (!turn || !text) return;
      setSubmitting(true);
      setError(null);
      try {
        setSession(await api.answer(document.id, sessionId, turn.turn_id, text));
        lastRecording.current = null;
        writeDraft(sessionId, turn.turn_id, "");
        setDraft("");
      } catch (caught) {
        setDraft(text); // kept so it can be submitted again
        setError(friendlyError(caught));
        if (caught instanceof ApiError && caught.code === "VIVA_TURN_NOT_OPEN") await load();
      } finally {
        setSubmitting(false);
      }
    },
    [document.id, sessionId, turn, load],
  );

  // Voice answers go straight from the transcript to the examiner (no review step); the
  // transcript then appears in the conversation as the student's answer.
  const transcribeRecording = useCallback(
    async (recording: Blob, timedOut = false) => {
      if (!turn) return;
      try {
        const result = await api.transcribe(document.id, sessionId, turn.turn_id, recording);
        lastRecording.current = null; // the recording is dropped once transcribed
        const text = result.text.trim();
        if (!text && !timedOut) {
          dispatch({ type: "TRANSCRIBE_ERROR", message: "No words were recognised. Please record again, or type your answer." });
          return;
        }
        dispatch({ type: "TRANSCRIBED" });
        await submitText(text || NO_ANSWER);
      } catch (caught) {
        dispatch({ type: "TRANSCRIBE_ERROR", message: friendlyError(caught) });
      }
    },
    [document.id, sessionId, turn, submitText],
  );

  const beginAnswer = useCallback(() => {
    if (!turn) return;
    const seconds = voice?.answer_time_limit_seconds ?? DEFAULT_ANSWER_SECONDS;
    setNow(Date.now());
    setDeadline((current) => (current?.turnId === turn.turn_id ? current : { turnId: turn.turn_id, at: Date.now() + seconds * 1000 }));
  }, [turn, voice]);

  const startRecording = async () => {
    if (!canAnswer || submitting) return;
    beginAnswer();
    stopSpeaking();
    setError(null);
    dispatch({ type: "MIC_REQUEST" });
    try {
      await recorder.start();
      dispatch({ type: "RECORD_STARTED" });
    } catch (caught) {
      const reason = caught instanceof RecorderError ? caught.reason : "failed";
      dispatch({ type: "MIC_DENIED", message: MIC_ERRORS[reason] });
      setTyping(true); // the microphone can't be used: offer the typed fallback for this answer
    }
  };

  const stopRecording = useCallback(
    async (timedOut = false) => {
      dispatch({ type: "RECORD_STOPPED" });
      try {
        const recording = await recorder.stop();
        lastRecording.current = recording; // kept in memory only, for one retry
        await transcribeRecording(recording, timedOut);
      } catch {
        dispatch({ type: "TRANSCRIBE_ERROR", message: MIC_ERRORS.failed });
      }
    },
    [recorder, transcribeRecording],
  );
  stopRecordingRef.current = () => void stopRecording(true); // the recorder's own maximum length was reached

  const cancelRecording = () => {
    recorder.cancel();
    lastRecording.current = null;
    dispatch({ type: "RECORD_CANCEL" });
  };

  const retryTranscription = async () => {
    if (!lastRecording.current) return;
    dispatch({ type: "RETRY_TRANSCRIBE" });
    await transcribeRecording(lastRecording.current);
  };

  // Keep the draft of the open turn, so a reload doesn't lose it.
  useEffect(() => {
    if (turn && canAnswer) writeDraft(sessionId, turn.turn_id, draft);
  }, [draft, turn, canAnswer, sessionId]);

  const busyVoice = phase.kind === "requesting_mic" || phase.kind === "recording" || phase.kind === "transcribing";

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!draft.trim() || submitting || evaluating || busyVoice) return;
    stopSpeaking();
    await submitText(draft);
  };

  // --- like a call: the microphone opens when the professor has finished asking ---------------------------

  useEffect(() => {
    if (!turn || !canAnswer || turn.evaluation_status !== "awaiting_answer" || submitting) return;
    if (autoStartedFor.current === turn.turn_id || phase.kind !== "idle" || speechSource === "checking") return;
    const questionDone = speechEndedFor === turn.turn_id || !speakAloud || !speechAvailable;
    if (!questionDone) return;
    autoStartedFor.current = turn.turn_id;
    beginAnswer();
    if (transcriptionAvailable && !typing && !draft.trim()) void startRecording();
    // startRecording is recreated every render; this runs when the question is done
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [turn, canAnswer, phase.kind, speechEndedFor, speakAloud, speechAvailable, speechSource, transcriptionAvailable, typing, submitting]);

  // --- the answer time limit: at zero, whatever was said or typed is submitted ---------------------------

  const remaining = deadline && turn && deadline.turnId === turn.turn_id && canAnswer ? Math.max(0, Math.ceil((deadline.at - now) / 1000)) : null;
  useEffect(() => {
    if (remaining !== 0 || !turn || timedOutFor.current === turn.turn_id || submitting) return;
    timedOutFor.current = turn.turn_id;
    if (phase.kind === "recording") void stopRecording(true);
    else if (phase.kind === "transcribing") return; // its result is submitted when it arrives
    else {
      stopSpeaking();
      void submitText(draft.trim() || NO_ANSWER);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [remaining]);
  const end = async () => {
    stopSpeaking();
    cancelRecording();
    try {
      const ended = await api.endSession(document.id, sessionId);
      setSession(ended);
      navigate("report"); // hanging up goes straight to the readiness report
    } catch (caught) {
      setError(friendlyError(caught));
    }
  };

  const toggleSpeakAloud = (on: boolean) => {
    setSpeakAloud(on);
    try {
      sessionStorage.setItem(SPEAK_KEY, on ? "on" : "off");
    } catch {
      /* ignore */
    }
    if (!on) stopSpeaking();
  };

  if (loadError && !session) {
    return (
      <div className="stack">
        <BackButton to={`/documents/${document.id}/viva`} label="Back to the Defence Room" />
        <Alert>{loadError}</Alert>
      </div>
    );
  }
  if (!session) return <Spinner label="Loading your session…" />;

  const answered = session.turns.filter((t) => t.evaluation_status === "evaluated");
  const question = turn ? questions.get(turn.question_id) : undefined;
  const activeExaminer = finished ? null : turn?.examiner ?? null;
  const liveMessage = announce(phase, evaluating);
  // Voice-first: the answer box appears for a transcript to review, a kept answer, or typing.
  // Voice is the default; the answer box is for typing, or to resubmit a kept answer.
  const showAnswerBox = !transcriptionAvailable || typing || (draft.trim().length > 0 && !busyVoice);
  const recording = phase.kind === "recording";
  const elapsed = callSeconds(session, now);

  // A call screen: top bar (back, title, timer); the examiners' pictures alone on the main stage;
  // the conversation panel holds everything to read and do (history, the current question,
  // the answer box and Submit); a call-style control bar at the bottom.
  return (
    <div className="call">
      <header className="call__top">
        <BackButton to={`/documents/${document.id}/viva`} label="Back to the Defence Room" />
        <div className="call__title">
          <h1 className="call__heading">Defence Session</h1>
          <span className="call__meta">
            <span className="call__timer" aria-label={`Call time ${formatClock(elapsed)}`}>{formatClock(elapsed)}</span>
            <span aria-hidden="true">·</span>
            <span aria-label={`${answered.length} of ${session.max_turns} answered`}>
              {answered.length}/{session.max_turns}
            </span>
          </span>
        </div>
        {sessionStatus(session.status)}
      </header>
      <div
        className="progress__bar call__progress"
        role="progressbar"
        aria-label={`${answered.length} of up to ${session.max_turns} answers assessed`}
        aria-valuemin={0}
        aria-valuemax={session.max_turns}
        aria-valuenow={answered.length}
      >
        <span style={{ width: `${Math.min(100, (answered.length / session.max_turns) * 100)}%` }} />
      </div>

      <p className="visually-hidden" aria-live="polite" role="status">
        {liveMessage}
      </p>

      <div className="call__body">
        <section className="call__stage" aria-label="Call">
          <ProfessorPanel active={activeExaminer} activity={professorActivity(phase, evaluating)} layout="call" />
        </section>

        <aside className="call__panel" aria-label="Conversation">
          <div className="call__panel-head">
            <h2>Conversation</h2>
          </div>

          <div className="call__panel-scroll">
            {session.notices.map((notice) => (
              <Alert key={notice} tone="info">
                {notice}
              </Alert>
            ))}
            <Conversation turns={session.turns} currentTurnId={finished ? null : turn?.turn_id ?? null} />

            {turn && !finished && (
              <section className="chat__current" aria-labelledby="current-question">
                <h3 id="current-question" className="visually-hidden" tabIndex={-1} ref={headingRef}>
                  {turn.prompt}
                </h3>
                {speechAvailable && canAnswer && (
                  <div className="voice-bar" role="group" aria-label="Question audio">
                    {phase.kind === "speaking" || phase.kind === "loading_question" ? (
                      <button type="button" className="button button--small" onClick={stopQuestion}>
                        <Icon name="stop" size={14} /> Stop
                      </button>
                    ) : (
                      <button
                        type="button"
                        className={`button button--small${phase.kind === "needs_gesture" ? " button--primary" : ""}`}
                        onClick={() => void speak()}
                        disabled={busyVoice}
                      >
                        {spokenFor.current === turn.turn_id && phase.kind !== "needs_gesture" ? (
                          <>
                            <Icon name="replay" size={14} /> Replay question
                          </>
                        ) : (
                          <>
                            <Icon name="play" size={14} /> Play question
                          </>
                        )}
                      </button>
                    )}
                    {phase.kind === "speaking" && (
                      <span className="voice-bar__speaking">
                        <span className="voice-bar__dot" aria-hidden="true" /> {examinerName(turn.examiner)} is speaking
                      </span>
                    )}
                    {phase.kind === "needs_gesture" && <span className="muted">Your browser needs a click to play audio.</span>}
                  </div>
                )}
                {question && question.thesis_evidence.length > 0 && (
                  <details className="details">
                    <summary>Show the part of your thesis this is about</summary>
                    {question.thesis_evidence.map((quote, index) => (
                      <ThesisQuote key={index} quote={quote.quote} page={`page ${quote.page_number}`} />
                    ))}
                  </details>
                )}
                {EVALUATING.has(turn.evaluation_status) && (
                  <div className="chat__msg chat__msg--examiner">
                    <div className="chat__bubble chat__bubble--typing">
                      <span className="thinking-dots" aria-hidden="true">
                        <span />
                        <span />
                        <span />
                      </span>
                      <span className="muted">Next professor's turn</span>
                    </div>
                  </div>
                )}
                {turn.evaluation_status === "failed" && <Alert tone="warning">{turnErrorText(turn.error_code)}</Alert>}
              </section>
            )}

            {finished && (
              <div className="chat__current">
                <p>
                  <strong>{session.status === "completed" ? "Session complete" : "Session ended"}</strong>. Your answers have been saved.
                </p>
                <Link className="button button--primary" to="report">
                  View your readiness report
                </Link>
              </div>
            )}
          </div>

          {error && <Alert>{error}</Alert>}
          {canAnswer && (
            <form id="answer-form" onSubmit={submit} className="form call__composer">
              {!transcriptionAvailable && voice !== null && (
                <p className="muted call__note">Voice answers aren't set up on this server, so type your answer.</p>
              )}
              {phase.kind === "transcribing" && <Spinner label="Transcribing your answer on the server… this can take a little while." />}
              {phase.kind === "requesting_mic" && <Spinner label="Waiting for microphone permission…" />}
              {phase.kind === "error" && (
                <Alert tone="warning">
                  <p>{phase.message}</p>
                  <div className="row">
                    {phase.retry === "transcribe" && lastRecording.current && (
                      <button type="button" className="button button--small" onClick={() => void retryTranscription()}>
                        Try transcribing again
                      </button>
                    )}
                    {phase.retry === "speak" && (
                      <button type="button" className="button button--small" onClick={() => void speak()}>
                        Try playing again
                      </button>
                    )}
                    <button type="button" className="button button--small" onClick={() => dispatch({ type: "DISMISS" })}>
                      Dismiss
                    </button>
                  </div>
                </Alert>
              )}
              {showAnswerBox && (
                <div className="field">
                  <label htmlFor="answer" className="visually-hidden">
                    Your answer
                  </label>
                  <textarea
                    id="answer"
                    ref={answerRef}
                    rows={4}
                    value={draft}
                    maxLength={MAX_ANSWER}
                    aria-describedby="answer-count"
                    onChange={(e) => setDraft(e.target.value)}
                    readOnly={busyVoice}
                    placeholder="Type your answer: explain your reasoning and refer to your work."
                  />
                  <small id="answer-count" className="field__hint">
                    {draft.length} / {MAX_ANSWER} characters
                    {typing && transcriptionAvailable ? " · typed" : ""}
                  </small>
                </div>
              )}
              {showAnswerBox && (
                <div className="row">
                  <button type="submit" className="button button--primary" disabled={submitting || !draft.trim() || busyVoice}>
                    {submitting ? "Submitting…" : "Submit answer"}
                  </button>
                </div>
              )}
            </form>
          )}
        </aside>
      </div>

      <footer className="call__controls" role="toolbar" aria-label="Call controls">
        {(recording || remaining !== null) && (
          <div className="call__recording">
            {recording && (
              <span className="recorder__live">
                <span className="recorder__dot" aria-hidden="true" /> Listening… {formatClock(recorder.elapsed)}
              </span>
            )}
            {remaining !== null && (
              <span
                className={`call__countdown${remaining <= WARN_SECONDS ? " is-warning" : ""}`}
                role="timer"
                aria-label={`Time left to answer ${formatClock(remaining)}`}
              >
                {formatClock(remaining)} left
              </span>
            )}
          </div>
        )}
        {recording && (
          <div className="call__recording">
            <div className="meter recorder__meter" role="meter" aria-label="Microphone level" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(recorder.level * 100)}>
              <span style={{ width: `${Math.round(recorder.level * 100)}%` }} />
            </div>
            <button type="button" className="button button--small" onClick={cancelRecording}>
              Cancel recording
            </button>
          </div>
        )}
        <div className="call__buttons">
          {canAnswer && transcriptionAvailable && (
            <div className="call__mic" role="group" aria-label="Answer by voice">
              {recording ? (
                <button type="button" className="call-btn call-btn--recording" onClick={() => void stopRecording()} aria-label="Submit answer" title="Submit answer">
                  <Icon name="check" size={22} />
                </button>
              ) : (
                <button
                  type="button"
                  className="call-btn call-btn--mic"
                  onClick={() => void startRecording()}
                  disabled={submitting || busyVoice}
                  aria-label="Record your answer"
                  title="Record your answer"
                >
                  <Icon name="mic" size={22} />
                </button>
              )}
            </div>
          )}
          {canAnswer && transcriptionAvailable && (
            <button
              type="button"
              className={`call-btn${typing ? " is-on" : ""}`}
              aria-pressed={typing}
              aria-label="Type your answer instead"
              title="Type your answer instead"
              onClick={() => {
                if (typing && !draft.trim()) setTyping(false);
                else {
                  if (phase.kind === "recording") cancelRecording();
                  beginAnswer();
                  setTyping(true);
                  setTimeout(() => answerRef.current?.focus(), 0);
                }
              }}
            >
              <Icon name="keyboard" size={20} />
            </button>
          )}
          {speechAvailable && !finished && (
            <button
              type="button"
              className="call-btn"
              aria-label={speakAloud ? "Mute professors' voice" : "Unmute professors' voice"}
              title={speakAloud ? "Mute professors' voice" : "Unmute professors' voice"}
              onClick={() => toggleSpeakAloud(!speakAloud)}
            >
              <Icon name={speakAloud ? "speaker" : "speaker-off"} size={20} />
            </button>
          )}
          {!finished && <HangUp onConfirm={end} />}
        </div>
      </footer>
    </div>
  );
}

/** Seconds since the session started (frozen once it has finished). */
function callSeconds(session: SessionView, now: number): number {
  const start = Date.parse(session.created_at);
  const stop = session.finished_at ? Date.parse(session.finished_at) : now;
  return Number.isFinite(start) ? Math.max(0, (stop - start) / 1000) : 0;
}

/** The red hang-up button, with an inline confirmation (no browser dialog). */
function HangUp({ onConfirm }: { onConfirm: () => Promise<void> }) {
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  return (
    <span className="call__hangup">
      {asking && (
        <span className="call__confirm" role="group" aria-label="End this defence session now?">
          <span>End this defence session now?</span>
          <button
            type="button"
            className="button button--danger button--small"
            disabled={busy}
            onClick={async () => {
              setBusy(true);
              try {
                await onConfirm();
              } finally {
                setBusy(false);
                setAsking(false);
              }
            }}
          >
            {busy ? "Ending…" : "Yes, end it"}
          </button>
          <button type="button" className="button button--small" onClick={() => setAsking(false)} disabled={busy}>
            Cancel
          </button>
        </span>
      )}
      <button type="button" className="call-btn call-btn--hangup" aria-label="End session" title="End session" onClick={() => setAsking(true)}>
        <Icon name="hangup" size={22} />
      </button>
    </span>
  );
}

/** The conversation so far, like a chat: each examiner question, then the student's answer and its feedback. */
function Conversation({ turns, currentTurnId }: { turns: TurnView[]; currentTurnId: number | null }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView?.({ block: "end" });
  }, [turns.length, turns[turns.length - 1]?.evaluation_status]);
  if (!turns.length) return <p className="muted">The conversation appears here as the examiners ask.</p>;
  return (
    <ol className="chat">
      {turns.map((t) => {
        const professor = PROFESSORS.find((p) => p.key === t.examiner);
        return (
          <li key={t.turn_id} className="chat__turn">
            <div className="chat__msg chat__msg--examiner">
              {professor && <img className="chat__avatar" src={professor.portrait} alt="" width={32} height={32} />}
              <div className="chat__bubble">
                <span className="chat__who">
                  {examinerName(t.examiner)} · {t.kind === "follow_up" ? "follow-up" : aspectLabel(t.aspect)}
                </span>
                <p className="history__prompt">{t.prompt}</p>
              </div>
            </div>
            {t.answer && (
              <div className="chat__msg chat__msg--student">
                <div className="chat__bubble">
                  <span className="chat__who">You</span>
                  <p className="history__answer">{t.answer}</p>
                </div>
              </div>
            )}
            {t.evaluation_status === "evaluated" && t.turn_id !== currentTurnId && <Feedback turn={t} />}
            {t.evaluation_status === "skipped_invalid" && (
              <p className="muted">Skipped: the part of your thesis this question was based on has changed.</p>
            )}
            {t.evaluation_status === "failed" && t.turn_id !== currentTurnId && <p className="muted">Not assessed.</p>}
            {t.evaluation_status === "awaiting_answer" && t.turn_id !== currentTurnId && <p className="muted">Not answered.</p>}
          </li>
        );
      })}
      <div ref={end} />
    </ol>
  );
}

function Feedback({ turn, title }: { turn: TurnView; title?: string }) {
  const outcome = turn.outcome ? OUTCOME[turn.outcome] : null;
  return (
    <div className="chat__feedback" role={title ? "status" : undefined}>
      <span className="chat__feedback-label">{title ?? "Feedback"}</span>
      <div className="row">
        {outcome && <Badge tone={outcome.tone}>{outcome.label}</Badge>}
        {turn.acknowledged_limitation && <Badge tone="good">Honestly acknowledged a limitation</Badge>}
      </div>
      {turn.feedback && (
        <Interpretation label="Examiner feedback (AI)">
          <p>{turn.feedback}</p>
        </Interpretation>
      )}
    </div>
  );
}
