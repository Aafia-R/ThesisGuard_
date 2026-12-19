import { PROFESSORS } from "../voice/professors";
import { Icon } from "./Icon";

export type Activity = "speaking" | "listening" | "considering" | "asking";

const ACTIVE_LABEL: Record<Activity, string> = {
  speaking: "Speaking",
  asking: "Asking",
  listening: "Listening to you",
  considering: "Thinking",
};

/**
 * The three-professor examination panel.
 *
 * The active professor is the examiner of the current turn (decided by the
 * backend). While that professor is SPEAKING their card is highlighted (green
 * border, sage background, a speaker icon by the status); otherwise it is marked
 * quietly as the current examiner and the other two are shown listening.
 * Without an active examiner (session finished) everyone is at rest.
 *
 * Portraits are static. `layout="call"` is the defence session's call screen: large
 * portraits side by side, with a gently pulsing ring around whoever is speaking
 * (no animation when the system asks for reduced motion). "row" shows the three
 * side by side with their focus; "column" is a compact list.
 */
export function ProfessorPanel({ active, activity, layout = "row" }: { active: string | null; activity: Activity; layout?: "row" | "column" | "call" }) {
  return (
    <section className={`panel-room panel-room--${layout}`} aria-label="Examination panel">
      {layout === "column" && <h2 className="panel-room__title">Examiners</h2>}
      <ul className="panel-room__list">
        {PROFESSORS.map((professor) => {
          const isActive = professor.key === active;
          const speaking = isActive && activity === "speaking";
          const status = isActive ? ACTIVE_LABEL[activity] : active ? "Listening" : "";
          const thinking = isActive && activity === "considering";
          const state = speaking
            ? " prof--active prof--speaking"
            : thinking
              ? " prof--active prof--thinking"
              : isActive
                ? " prof--active"
                : active
                  ? " prof--listening"
                  : "";
          return (
            <li key={professor.key} className={`prof${state}`} aria-current={isActive ? "true" : undefined}>
              <div className="prof__portrait">
                <img src={professor.portrait} alt="" width={128} height={128} />
              </div>
              <div className="prof__text">
                <strong className="prof__name">{professor.name}</strong>
                {layout !== "call" && <span className="prof__role">{professor.title}</span>}
                {layout === "row" && <span className="prof__focus">{professor.focus}</span>}
                {status && (
                  <span className="prof__status" data-testid={`status-${professor.key}`}>
                    {speaking && (
                      <span className="prof__sound">
                        <Icon name="speaker" size={14} />
                      </span>
                    )}
                    {status}
                    {thinking && (
                      <span className="thinking-dots" aria-hidden="true">
                        <span />
                        <span />
                        <span />
                      </span>
                    )}
                  </span>
                )}
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
