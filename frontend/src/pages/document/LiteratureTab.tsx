import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../../api/endpoints";
import type { LiteratureView, WorkView } from "../../api/types";
import { Alert, Badge, Empty, Spinner } from "../../components/ui";
import { friendlyError } from "../../lib/errors";
import { usePolling } from "../../lib/usePolling";
import { useDocument } from "./DocumentLayout";

/**
 * Relevant papers for the thesis. The first time the tab is opened for a processed thesis
 * with no literature yet, the search starts by itself (once per visit): the backend plans
 * keywords from the analysis (never sentences of the thesis) and searches them in OpenAlex
 * and Crossref. Only the papers are listed (de-duplicated). "Search again" clears the stored papers and
 * runs a fresh search, e.g. after the search terms improved or the thesis was re-analysed.
 */
export function LiteratureTab() {
  const { document } = useDocument();
  const [literature, setLiterature] = useState<LiteratureView | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Guards the automatic first search: at most once per visit, also under React StrictMode.
  const autoStarted = useRef(false);

  const load = useCallback(async () => {
    try {
      setLiterature(await api.getLiterature(document.id));
    } catch (caught) {
      setError(friendlyError(caught));
    }
  }, [document.id]);

  useEffect(() => {
    void load();
  }, [load]);

  const searching = literature?.searches.some((s) => s.status === "queued" || s.status === "running") ?? false;
  usePolling(searching, load, 3000);

  const findPapers = async (fresh = false) => {
    if (busy || searching) return;
    setBusy(true);
    setError(null);
    try {
      if (fresh) await api.deleteLiterature(document.id);
      const plan = await api.planLiterature(document.id);
      const queries = plan.queries.map((q) => q.query).filter(Boolean);
      if (!queries.length) {
        setError("No search keywords could be found in your thesis analysis.");
        return;
      }
      await api.startLiteratureSearch(document.id, queries, plan.sources);
      await load();
    } catch (caught) {
      setError(friendlyError(caught));
    } finally {
      setBusy(false);
    }
  };

  const ready = document.processing_status === "completed";
  // Only the papers are shown: one entry per paper even if several searches found it.
  const works = uniqueWorks(literature?.works ?? []);
  const lastSearch = [...(literature?.searches ?? [])].sort((a, b) => b.approved_at.localeCompare(a.approved_at))[0];
  const lastFailed = lastSearch?.status === "failed";
  useEffect(() => {
    if (!ready || !literature || autoStarted.current) return;
    autoStarted.current = true;
    if (literature.searches.length === 0 && literature.works.length === 0) void findPapers();
    // findPapers is recreated every render; this runs only when the literature first arrives.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, literature]);

  if (!ready) {
    return <Alert tone="info">Process your thesis first (see Overview).</Alert>;
  }

  return (
    <div className="stack">
      <section className="card" aria-label="Relevant papers">
        {error && <Alert>{error}</Alert>}
        {!literature && !error && <Spinner label="Loading…" />}
        {(busy || searching) && <Spinner label="Finding papers…" />}
        {literature && !busy && !searching && (literature.searches.length > 0 || works.length > 0) && (
          <div className="row row--end">
            <button type="button" className="button" onClick={() => void findPapers(true)}>
              Search again
            </button>
          </div>
        )}
        {literature && !busy && !searching && !error && works.length === 0 && (
          <Empty title={lastFailed ? "Papers couldn't be found this time." : "No papers yet."} />
        )}
        {works.length > 0 && (
          <ul className="works">
            {works.map((work) => (
              <WorkItem key={work.work_id} work={work} />
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}

function uniqueWorks(works: WorkView[]): WorkView[] {
  const seen = new Set<string>();
  return works.filter((work) => {
    const key = (work.doi ?? "").toLowerCase() || work.title.trim().toLowerCase();
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function safeLink(url: string | null): string | null {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch {
    return null;
  }
}

function WorkItem({ work }: { work: WorkView }) {
  // Literature metadata comes from external services: it is shown as plain text
  // only (React escapes it) and only http(s) links are ever rendered.
  const link = safeLink(work.doi ? `https://doi.org/${work.doi}` : work.url);
  const authors = work.authors.length > 3 ? `${work.authors.slice(0, 3).join(", ")} et al.` : work.authors.join(", ");
  return (
    <li className="work">
      {work.retracted && (
        <div className="work__badges">
          <Badge tone="low">Retracted — not used</Badge>
        </div>
      )}
      <p className="work__title">
        {link ? (
          <a href={link} target="_blank" rel="noopener noreferrer">
            {work.title}
          </a>
        ) : (
          work.title
        )}
      </p>
      <p className="muted">{[authors, work.year, work.venue].filter(Boolean).join(" · ")}</p>
    </li>
  );
}
