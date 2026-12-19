// Every backend endpoint the interface uses, in one place (paths and bodies
// exactly as in backend/modules/*/routes.py).

import { request } from "./client";
import type {
  AnalysisView,
  DocumentDetail,
  DocumentSummary,
  JobView,
  LiteratureView,
  QuestionSetView,
  QuestionsView,
  ReportView,
  SearchPlan,
  SearchView,
  SessionSummary,
  SessionView,
  TokenResponse,
  TranscriptView,
  User,
  VoiceStatus,
} from "./types";

const doc = (id: number) => `/documents/${id}`;

export const api = {
  // auth
  register: (email: string, password: string) =>
    request<User>("/auth/register", { method: "POST", body: { email, password } }),
  login: (email: string, password: string) =>
    request<TokenResponse>("/auth/login", { method: "POST", body: { email, password } }),
  me: () => request<User>("/auth/me"),

  // server status (demo_mode: the keyless demo provider answers every AI task)
  health: () => request<{ status: string; demo_mode?: boolean }>("/health"),

  // documents
  listDocuments: () => request<DocumentSummary[]>("/documents/"),
  uploadSampleDocument: () => request<DocumentSummary>("/documents/sample", { method: "POST" }),
  uploadDocument: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<DocumentSummary>("/documents/upload", { method: "POST", form });
  },
  processDocument: (id: number) => request<DocumentDetail>(`${doc(id)}/process`, { method: "POST" }),
  getDocument: (id: number) => request<DocumentDetail>(doc(id)),
  deleteDocument: (id: number) => request<void>(doc(id), { method: "DELETE" }),
  rebuildIndex: (id: number) => request<unknown>(`${doc(id)}/index`, { method: "POST" }),

  // analysis
  startAnalysis: (id: number, aspects?: string[]) =>
    request<JobView>(`${doc(id)}/analysis`, { method: "POST", body: aspects ? { aspects } : undefined }),
  getAnalysisJob: (id: number, jobId: number) => request<JobView>(`${doc(id)}/analysis/jobs/${jobId}`),
  getAnalysis: (id: number) => request<AnalysisView>(`${doc(id)}/analysis`),

  // literature
  planLiterature: (id: number) => request<SearchPlan>(`${doc(id)}/literature/plan`, { method: "POST" }),
  startLiteratureSearch: (id: number, queries: string[], sources: string[]) =>
    request<SearchView>(`${doc(id)}/literature/searches`, {
      method: "POST",
      body: { queries, sources },
    }),
  getLiterature: (id: number) => request<LiteratureView>(`${doc(id)}/literature`),
  deleteLiterature: (id: number) => request<unknown>(`${doc(id)}/literature`, { method: "DELETE" }),

  // questions
  generateQuestions: (id: number, useLiterature: boolean) =>
    request<QuestionSetView>(`${doc(id)}/questions`, { method: "POST", body: { use_literature: useLiterature } }),
  getQuestionSet: (id: number, setId: number) => request<QuestionSetView>(`${doc(id)}/questions/sets/${setId}`),
  getQuestions: (id: number, includeCandidates = false) =>
    request<QuestionsView>(`${doc(id)}/questions${includeCandidates ? "?include_candidates=true" : ""}`),
  reselectQuestions: (id: number) => request<QuestionsView>(`${doc(id)}/questions/reselect`, { method: "POST" }),
  deleteQuestions: (id: number) => request<unknown>(`${doc(id)}/questions`, { method: "DELETE" }),

  // viva
  listSessions: (id: number) => request<SessionSummary[]>(`${doc(id)}/viva/sessions`),
  startSession: (id: number, maxTurns: number) =>
    request<SessionView>(`${doc(id)}/viva/sessions`, { method: "POST", body: { max_turns: maxTurns } }),
  getSession: (id: number, sessionId: number) => request<SessionView>(`${doc(id)}/viva/sessions/${sessionId}`),
  answer: (id: number, sessionId: number, turnId: number, answer: string) =>
    request<SessionView>(`${doc(id)}/viva/sessions/${sessionId}/answers`, {
      method: "POST",
      body: { turn_id: turnId, answer },
    }),
  endSession: (id: number, sessionId: number) =>
    request<SessionView>(`${doc(id)}/viva/sessions/${sessionId}/end`, { method: "POST" }),
  getReport: (id: number, sessionId: number) => request<ReportView>(`${doc(id)}/viva/sessions/${sessionId}/report`),

  // voice (CP13): local, turn-based; the professor only ever speaks the stored question of a turn
  voiceStatus: () => request<VoiceStatus>("/voice/status"),
  turnSpeech: (id: number, sessionId: number, turnId: number, signal?: AbortSignal) =>
    request<Blob>(`${doc(id)}/viva/sessions/${sessionId}/turns/${turnId}/speech`, { binary: true, signal }),
  transcribe: (id: number, sessionId: number, turnId: number, recording: Blob) =>
    request<TranscriptView>(`${doc(id)}/viva/sessions/${sessionId}/turns/${turnId}/transcribe`, {
      method: "POST",
      blob: recording,
    }),
};
