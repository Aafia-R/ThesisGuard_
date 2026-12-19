import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { Outlet, useMatch, useParams } from "react-router-dom";
import { api } from "../../api/endpoints";
import type { DocumentDetail } from "../../api/types";
import { Alert, Spinner } from "../../components/ui";
import { friendlyError } from "../../lib/errors";
import { BackButton } from "../../components/BackButton";
import { isNotFound } from "../DocumentsPage";

interface DocumentState {
  document: DocumentDetail;
  reload: () => Promise<void>;
}

const DocumentContext = createContext<DocumentState | null>(null);

export function useDocument(): DocumentState {
  const context = useContext(DocumentContext);
  if (!context) throw new Error("useDocument must be used inside DocumentLayout");
  return context;
}

export function DocumentLayout() {
  const documentId = Number(useParams().documentId);
  const [document, setDocument] = useState<DocumentDetail | null>(null);
  const [error, setError] = useState<{ message: string; notFound: boolean } | null>(null);
  // A running defence session is a full "call" screen with its own top bar.
  const inCall = useMatch("/documents/:documentId/viva/:sessionId");
  // One masthead title per tab.
  const onOverview = useMatch("/documents/:documentId");
  const onLiterature = useMatch("/documents/:documentId/literature");
  const onReport = useMatch("/documents/:documentId/viva/:sessionId/report");
  const pageTitle = onOverview ? "Overview" : onLiterature ? "Relevant Papers" : "Your Defence Room";

  const reload = useCallback(async () => {
    try {
      setDocument(await api.getDocument(documentId));
      setError(null);
    } catch (caught) {
      setError({ message: friendlyError(caught), notFound: isNotFound(caught) });
    }
  }, [documentId]);

  useEffect(() => {
    if (!Number.isInteger(documentId) || documentId < 1) {
      setError({ message: "This thesis doesn't exist, or it isn't yours.", notFound: true });
      return;
    }
    setDocument(null);
    void reload();
  }, [documentId, reload]);

  if (error && !document) {
    return (
      <div className="stack">
        <BackButton to="/" label="Back to my theses" />
        <Alert title={error.notFound ? "Thesis not found" : "Could not load this thesis"}>
          {error.notFound ? "This thesis doesn't exist, or it isn't yours." : error.message}
        </Alert>
      </div>
    );
  }
  if (!document) return <Spinner label="Loading your thesis…" />;

  return (
    <DocumentContext.Provider value={{ document, reload }}>
      <div className="stack">
        {!inCall && (
        <div className="page-title page-title--center">
          {/* Back goes one level up: Report → Defence Room → Overview → My Theses (Literature → Overview). */}
          {onReport ? (
            <BackButton to={`/documents/${document.id}/viva`} label="Back to the Defence Room" />
          ) : onOverview ? (
            <BackButton to="/" label="Back to my theses" />
          ) : (
            <BackButton to={`/documents/${document.id}`} label="Back to Overview" />
          )}
          <h1 className="page-title__doc page-heading">{pageTitle}</h1>
        </div>
        )}
        {/* The thesis sections (Overview · Literature · Defence Room) are in the sidebar (Layout.tsx). */}
        <Outlet />
      </div>
    </DocumentContext.Provider>
  );
}
