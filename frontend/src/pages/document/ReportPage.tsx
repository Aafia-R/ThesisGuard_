import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { api } from "../../api/endpoints";
import type { ReportView } from "../../api/types";
import { BackButton } from "../../components/BackButton";
import { Alert, Badge, Empty, Section, Spinner } from "../../components/ui";
import { friendlyError } from "../../lib/errors";
import { BAND, aspectLabel } from "../../lib/labels";
import { useDocument } from "./DocumentLayout";

const BAND_TONE: Record<string, "good" | "mid" | "low" | "neutral"> = {
  ready: "good",
  developing: "mid",
  needs_work: "low",
  not_assessed: "neutral",
};

export function ReportPage() {
  const { document } = useDocument();
  const sessionId = Number(useParams().sessionId);
  const [view, setView] = useState<ReportView | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getReport(document.id, sessionId)
      .then(setView)
      .catch((caught) => setError(friendlyError(caught)));
  }, [document.id, sessionId]);

  if (error) {
    return (
      <div className="stack">
        <BackButton to={`/documents/${document.id}/viva`} label="Back to the Defence Room" />
        <Alert>{error}</Alert>
      </div>
    );
  }
  if (!view) return <Spinner label="Preparing your report…" />;
  const report = view.report;
  const assessed = report.aspects.filter((a) => a.assessed);
  const score = report.readiness_score;
  const minAnswers = report.min_answers_for_readiness ?? 5;

  return (
    <div className="stack">
      <Section title="Readiness Report">
        {report.answers_evaluated === 0 ? (
          <Empty title="No answers were assessed in this session">Answer some questions to see your estimate.</Empty>
        ) : (
          <div className="readiness">
            <div className="readiness__score">
              {report.readiness_available && score !== null ? (
                <span className="readiness__value">{Math.round(score * 100)}%</span>
              ) : (
                <span className="readiness__pending">Answer at least {minAnswers} questions to see your readiness</span>
              )}
              <span className="muted readiness__label">
                Defence readiness (rough estimate)
                <span
                  className="info-dot"
                  role="img"
                  aria-label="Based on your answers so far. Not a prediction of your real result."
                  title="Based on your answers so far. Not a prediction of your real result."
                >
                  i
                </span>
              </span>
            </div>
            <div>
              <Badge tone={BAND_TONE[report.readiness_band] ?? "neutral"}>{BAND[report.readiness_band] ?? report.readiness_band}</Badge>
              <p className="muted">
                {report.aspects_assessed} of {report.aspects_total} research aspects assessed · {report.answers_evaluated}{" "}
                answer{report.answers_evaluated === 1 ? "" : "s"} assessed
              </p>
            </div>
          </div>
        )}
      </Section>

      <Section title="By Research Aspect">
        <ul className="aspects">
          {report.aspects.map((aspect) => (
            <li key={aspect.aspect} className="aspects__item">
              <div className="aspects__head">
                <h4 className="aspects__name">{aspectLabel(aspect.aspect)}</h4>
                <Badge tone={BAND_TONE[aspect.band] ?? "neutral"}>{BAND[aspect.band] ?? aspect.band}</Badge>
              </div>
              {aspect.assessed ? (
                <>
                  <div
                    className="meter"
                    role="meter"
                    aria-label={`How well you answered on ${aspectLabel(aspect.aspect)}`}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={Math.round(aspect.mastery * 100)}
                  >
                    <span style={{ width: `${Math.round(aspect.mastery * 100)}%` }} />
                  </div>
                  <p className="muted">
                    {aspect.answers} answer{aspect.answers === 1 ? "" : "s"}: {aspect.outcomes.strong} strong, {aspect.outcomes.partial} partly there,{" "}
                    {aspect.outcomes.weak} needing more work
                  </p>
                </>
              ) : (
                <p className="muted">Not assessed in this session.</p>
              )}
            </li>
          ))}
        </ul>
        {assessed.length === 0 && <p className="muted">No aspect was assessed yet.</p>}
      </Section>

      <Section title="What to Study Next">
        {report.study_areas.length === 0 ? (
          <Empty title={report.answers_evaluated ? "No weak areas stood out in this session." : "Nothing yet."} />
        ) : (
          <ul className="study">
            {report.study_areas.map((area) => (
              <li key={area.aspect}>
                <h4 className="study__name">{aspectLabel(area.aspect)}</h4>
                {area.missed_points.length > 0 && (
                  <>
                    <p className="muted">Points your answers missed (AI suggestions):</p>
                    <ul>
                      {area.missed_points.map((point) => (
                        <li key={point}>{point}</li>
                      ))}
                    </ul>
                  </>
                )}
              </li>
            ))}
          </ul>
        )}
        {report.not_assessed.length > 0 && (
          <p className="muted">
            Not assessed yet: {report.not_assessed.map(aspectLabel).join(", ")}. Another defence session can cover them.
          </p>
        )}
      </Section>
    </div>
  );
}
