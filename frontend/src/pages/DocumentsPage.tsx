import { useCallback, useEffect, useRef, useState, type ChangeEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ApiError } from "../api/client";
import { api } from "../api/endpoints";
import type { DocumentSummary } from "../api/types";
import { Alert, Badge, Empty, Section, Spinner } from "../components/ui";
import { friendlyError } from "../lib/errors";
import { useDemoMode } from "../lib/useDemoMode";

type UploadStage = "idle" | "uploading" | "processing";

export function processingBadge(status: string) {
  switch (status) {
    case "completed":
      return <Badge tone="good">Ready</Badge>;
    case "processing":
      return <Badge tone="info">Processing</Badge>;
    case "failed":
      return <Badge tone="low">Processing failed</Badge>;
    default:
      return <Badge>Not processed yet</Badge>;
  }
}

export function DocumentsPage() {
  const navigate = useNavigate();
  const [documents, setDocuments] = useState<DocumentSummary[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [stage, setStage] = useState<UploadStage>("idle");
  const inputRef = useRef<HTMLInputElement>(null);
  const demo = useDemoMode();

  const load = useCallback(async () => {
    try {
      setDocuments(await api.listDocuments());
      setLoadError(null);
    } catch (error) {
      setLoadError(friendlyError(error));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const onFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || stage !== "idle") return;
    setUploadError(null);
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadError("Please choose a PDF file. ThesisGuard currently supports PDF theses only.");
      return;
    }
    await addDocument(() => api.uploadDocument(file));
  };

  const onSample = async () => {
    if (stage !== "idle") return;
    setUploadError(null);
    await addDocument(() => api.uploadSampleDocument());
  };

  const addDocument = async (upload: () => Promise<DocumentSummary>) => {
    setStage("uploading");
    let uploaded: DocumentSummary | null = null;
    try {
      uploaded = await upload();
      setStage("processing");
      const processed = await api.processDocument(uploaded.id);
      if (processed.processing_status === "failed") {
        setUploadError(processed.processing_error ?? "Your thesis was uploaded but could not be processed.");
        await load();
        return;
      }
      navigate(`/documents/${uploaded.id}`);
    } catch (error) {
      setUploadError(
        uploaded
          ? `Your thesis was uploaded, but processing did not finish: ${friendlyError(error)} You can retry from its page.`
          : friendlyError(error),
      );
      await load();
    } finally {
      setStage("idle");
    }
  };

  const busy = stage !== "idle";

  return (
    <div className="stack">
      <div className="page-title page-title--center">
        <h1 className="page-heading">My Theses</h1>
      </div>

      <Section
        title="Upload a Thesis"
      >
        <div className="upload">
          <input
            ref={inputRef}
            id="thesis-file"
            type="file"
            accept="application/pdf,.pdf"
            className="visually-hidden"
            onChange={onFile}
            disabled={busy}
          />
          <label htmlFor="thesis-file" className={`button button--primary${busy ? " is-disabled" : ""}`} aria-disabled={busy}>
            Choose PDF…
          </label>
          <button type="button" className="button" onClick={() => void onSample()} disabled={busy}>
            Try the sample thesis
          </button>
          {stage === "uploading" && <Spinner label="Uploading your thesis…" />}
          {stage === "processing" && <Spinner label="Reading and structuring your thesis… this can take a minute." />}
        </div>
        <p className="muted upload__hint">
          Upload your thesis as a PDF only, or try the fictional sample thesis
          {demo ? " (recommended in demo mode)." : "."}
        </p>
        {uploadError && <Alert>{uploadError}</Alert>}
      </Section>

      <Section title="Your Documents">
        {loadError && <Alert>{loadError}</Alert>}
        {!documents && !loadError && <Spinner label="Loading your documents…" />}
        {documents && documents.length === 0 && (
          <Empty title="No theses yet">Upload your thesis PDF above to get started.</Empty>
        )}
        {documents && documents.length > 0 && (
          <ul className="doc-list">
            {documents.map((d, index) => (
              <li key={d.id} className="doc-list__item">
                <span className="doc-list__title">
                  <span className="doc-list__number">{index + 1}.</span>
                  <Link to={`/documents/${d.id}`} className="doc-list__name">
                    {d.original_filename}
                  </Link>
                </span>
                {d.processing_status !== "completed" && processingBadge(d.processing_status)}
              </li>
            ))}
          </ul>
        )}
      </Section>
    </div>
  );
}

export function isNotFound(error: unknown): boolean {
  return error instanceof ApiError && error.status === 404;
}
