import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ApiError } from "../../api/client";
import { api } from "../../api/endpoints";
import type { SessionSummary } from "../../api/types";
import { Alert, Badge, Empty, Section, Spinner } from "../../components/ui";
import { friendlyError } from "../../lib/errors";
import { EXAMINERS } from "../../lib/labels";
import { Dropdown } from "../../components/Dropdown";
import { PROFESSORS } from "../../voice/professors";
import { useDocument } from "./DocumentLayout";

const LENGTHS = [5, 10, 15, 20];

export function sessionStatus(status: string) {
  switch (status) {
    case "active":
      return <Badge tone="info">In progress</Badge>;
    case "evaluating":
      return <Badge tone="info">Checking an answer</Badge>;
    case "completed":
      return <Badge tone="good">Completed</Badge>;
    default:
      return <Badge>Ended early</Badge>;
  }
}

/** Sessions numbered oldest = 1, listed newest first. */
function numbered(sessions: SessionSummary[]) {
  const oldestFirst = [...sessions].sort((a, b) => a.created_at.localeCompare(b.created_at));
  const number = new Map(oldestFirst.map((s, i) => [s.session_id, i + 1]));
  return [...sessions]
    .sort((a, b) => b.created_at.localeCompare(a.created_at))
    .map((session) => ({ session, number: number.get(session.session_id) ?? 0 }));
}

export function VivaTab() {
  const { document } = useDocument();
  const navigate = useNavigate();
  const [sessions, setSessions] = useState<SessionSummary[] | null>(null);
  const [length, setLength] = useState(10);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setSessions(await api.listSessions(document.id));
    } catch (caught) {
      setError(friendlyError(caught));
    }
  }, [document.id]);

  useEffect(() => {
    void load();
  }, [load]);

  const open = sessions?.find((s) => s.status === "active" || s.status === "evaluating") ?? null;

  const start = async () => {
    if (starting || open) return;
    setStarting(true);
    setError(null);
    try {
      const session = await api.startSession(document.id, length);
      navigate(`${session.session_id}`);
    } catch (caught) {
      setError(friendlyError(caught));
      if (caught instanceof ApiError && caught.code === "VIVA_SESSION_OPEN") await load();
    } finally {
      setStarting(false);
    }
  };

  if (document.processing_status !== "completed") {
    return <Alert tone="info">Process your thesis first (see Overview).</Alert>;
  }

  return (
    <div className="stack">
      <section className="card" aria-label="Your examiners">
        <ul className="panel">
          {PROFESSORS.map((professor) => (
            <li key={professor.key} className="panel__member">
              <img className="panel__portrait" src={professor.portrait} alt="" width={96} height={96} />
              <h4 className="panel__name">{professor.name}</h4>
              <span className="panel__role">{professor.title}</span>
              <p className="panel__focus">Asks about {EXAMINERS[professor.key].focus}.</p>
            </li>
          ))}
        </ul>
        {error && <Alert>{error}</Alert>}
        {open ? null : (
          <div className="stack stack--tight start-form">
            <Dropdown label="Number of questions" value={length} options={LENGTHS.map((n) => ({ value: n, label: `Up to ${n}` }))} onChange={setLength} />
            <div className="start-form__action">
              <button type="button" className="button button--primary" onClick={start} disabled={starting}>
                {starting ? "Starting…" : "Start defence"}
              </button>
            </div>
          </div>
        )}
      </section>

      <Section title="Your Defence Sessions">
        {!sessions && !error && <Spinner label="Loading sessions…" />}
        {sessions && sessions.length === 0 && <Empty title="No defence sessions yet." />}
        {sessions && sessions.length > 0 && (
          <ul className="doc-list">
            {numbered(sessions).map(({ session, number }) => {
              const running = session.status === "active" || session.status === "evaluating";
              return (
                <li key={session.session_id} className="doc-list__item">
                  <span className="doc-list__name">Session {number}</span>
                  {running ? (
                    <Link className="button button--primary button--small" to={`${session.session_id}`}>
                      Continue
                    </Link>
                  ) : (
                    <Link className="button button--primary button--small" to={`${session.session_id}/report`}>
                      Report
                    </Link>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </Section>
    </div>
  );
}
