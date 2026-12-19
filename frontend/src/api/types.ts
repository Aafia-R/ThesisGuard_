// Response shapes of the ThesisGuard API, copied from the backend's Pydantic
// schemas (FastAPI OpenAPI). Only fields the interface reads are typed
// precisely; nothing here is invented.

export interface User {
  id: number;
  email: string;
}

export interface TokenResponse {
  access_token: string;
  token_type?: string;
}

export interface DocumentSummary {
  id: number;
  original_filename: string;
  file_size: number;
  status: string;
  processing_status: string; // pending | processing | completed | failed
  page_count: number | null;
  uploaded_at: string;
  processed_at: string | null;
  processing_error: string | null;
}

export interface DocumentDetail extends DocumentSummary {
  page_summary: { total_pages: number; pages_with_text: number; ocr_pages: number; blank_pages: number } | null;
  structure_summary: { section_count: number; uncertain_count: number } | null;
}

export interface RunSummary {
  aspect: string;
  status: string; // running | succeeded | failed | ...
  error_code: string | null;
  started_at: string;
  finished_at: string | null;
}

export interface JobView {
  job_id: number;
  status: string; // queued | running | succeeded | partially_succeeded | failed | cancelled
  aspects: string[];
  aspects_done: number;
  error_code: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  runs: RunSummary[];
}

export interface EvidenceView {
  page_number: number;
  page_label: string | null;
  quote: string | null;
  section_label: string | null;
  role: string; // support | contradiction | context
  location_valid: boolean;
}

export interface ItemView {
  kind: string;
  statement: string;
  status: string; // stated | inferred | contradictory | uncertain | missing | not_assessed
  reasoning: string | null;
  evidence: EvidenceView[];
}

export interface AspectView {
  aspect: string;
  label: string;
  analysed_at: string | null;
  structure_changed_since: boolean;
  items: ItemView[];
}

export interface AnalysisView {
  document_id: number;
  aspects: AspectView[];
  latest_attempts: RunSummary[];
  notice?: string;
}

export interface PlannedQuery {
  aspect: string;
  query: string;
  terms: string[];
}

export interface SearchPlan {
  queries: PlannedQuery[];
  sources: string[];
  warning: string;
  acknowledgement_required?: boolean;
}

export interface SearchView {
  search_id: number;
  status: string; // queued | running | succeeded | failed | cancelled
  queries: string[];
  sources: string[];
  works_found: number;
  error_code: string | null;
  approved_at: string;
  finished_at: string | null;
}

export interface WorkView {
  work_id: number;
  title: string;
  authors: string[];
  year: number | null;
  venue: string | null;
  doi: string | null;
  url: string | null;
  verification: string; // crossref_verified | unverified
  retracted: boolean;
  usable_as_evidence: boolean;
  abstract_excerpt: string | null;
  abstract_truncated: boolean;
}

export interface LiteratureView {
  searches: SearchView[];
  works: WorkView[];
  notice?: string;
}

export interface QuestionSetView {
  set_id: number;
  status: string; // queued | running | succeeded | superseded | failed | cancelled
  aspects: string[];
  aspects_done: string[];
  use_literature: boolean;
  current_content: boolean;
  notices: string[];
  selected_count: number;
  error_code: string | null;
  created_at: string;
  finished_at: string | null;
}

export interface ThesisQuote {
  page_number: number;
  quote: string | null;
}

export interface ExternalReference {
  work_id: number | null;
  title: string | null;
  doi: string | null;
  basis: string;
  verification: string | null;
  retracted: boolean | null;
}

export interface QuestionView {
  question_id: number;
  rank: number | null;
  selected: boolean;
  aspect: string;
  category: string;
  difficulty: string; // justify | probe | challenge
  examiner: string;
  text: string;
  thesis_evidence: ThesisQuote[];
  external_references: ExternalReference[];
  examiner_reasoning: string;
  literature_link: string | null;
  expected_answer_points: string[];
  follow_ups: string[];
  valid: boolean;
  invalid_reasons: string[];
}

export interface QuestionsView {
  question_set: QuestionSetView | null;
  questions: QuestionView[];
  notice?: string;
}

export interface TurnView {
  turn_id: number;
  position: number;
  kind: string; // question | follow_up
  question_id: number;
  aspect: string;
  examiner: string;
  prompt: string;
  answer: string | null;
  evaluation_status: string; // awaiting_answer | queued | running | evaluated | failed | skipped_invalid
  outcome: string | null; // strong | partial | weak
  addressed_points: number[] | null;
  feedback: string | null;
  acknowledged_limitation: boolean | null;
  error_code: string | null;
}

export interface SessionView {
  session_id: number;
  set_id: number;
  status: string; // active | evaluating | completed | ended_by_student
  current_turn: TurnView | null;
  turns: TurnView[];
  mastery: Record<string, number>;
  turns_used: number;
  max_turns: number;
  notices: string[];
  created_at: string;
  finished_at: string | null;
}

export interface SessionSummary {
  session_id: number;
  status: string;
  turns_used: number;
  created_at: string;
  finished_at: string | null;
}

export interface ReportAspect {
  aspect: string;
  mastery: number;
  assessed: boolean;
  answers: number;
  outcomes: { strong: number; partial: number; weak: number };
  band: string; // ready | developing | needs_work | not_assessed
}

export interface Report {
  readiness_score: number | null;
  readiness_band: string;
  aspects_assessed: number;
  aspects_total: number;
  aspects: ReportAspect[];
  strengths: string[];
  weaknesses: string[];
  not_assessed: string[];
  study_areas: { aspect: string; mastery: number; missed_points: string[] }[];
  answers_evaluated: number;
  readiness_available: boolean;      // false until min_answers_for_readiness answers were assessed
  min_answers_for_readiness: number;
  calibrated: boolean;
  calibration_notice: string;
}

export interface ReportView {
  session_id: number;
  status: string;
  report: Report;
}

export interface VoiceEngineStatus {
  available: boolean;
  reason: string | null;
}

export interface VoiceStatus {
  enabled: boolean;
  answer_time_limit_seconds?: number; // each answer's time limit (ANSWER_TIME_LIMIT_SECONDS)
  speech: VoiceEngineStatus;
  transcription: VoiceEngineStatus;
  language: string;
  max_seconds: number;
  max_bytes: number;
  accepted_types: string[];
  local_only: boolean;
}

export interface TranscriptView {
  text: string;
  duration_seconds: number;
  language: string;
  review_required: boolean;
  notice: string;
}
