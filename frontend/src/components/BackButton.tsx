import { Link } from "react-router-dom";
import { Icon } from "./Icon";

/** The one way back on every page: a round arrow at the top left, with a tooltip and screen-reader label. */
export function BackButton({ to, label }: { to: string; label: string }) {
  return (
    <Link to={to} className="back-button" aria-label={label} title={label}>
      <Icon name="back" size={18} />
    </Link>
  );
}
