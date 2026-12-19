import { Link, NavLink, Outlet, useMatch } from "react-router-dom";
import { useAuth } from "../auth/AuthContext";
import { useDemoMode } from "../lib/useDemoMode";
import { Icon } from "./Icon";

/**
 * The app shell: a quiet left sidebar (brand, "My theses", and the open thesis's
 * sections) and a spacious white content area. On narrow screens the sidebar
 * becomes a top bar.
 */
export function Layout() {
  const { user, logout } = useAuth();
  const demo = useDemoMode();
  const inDocument = useMatch("/documents/:documentId/*");
  const documentId = inDocument?.params.documentId;
  const base = documentId ? `/documents/${documentId}` : null;
  const link = ({ isActive }: { isActive: boolean }) => `sidenav__link${isActive ? " is-active" : ""}`;

  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <aside className="sidebar">
        <Link to="/" className="brand" aria-label="ThesisGuard home">
          <span className="brand__mark" aria-hidden="true">
            <Icon name="shield" size={22} />
          </span>
          <span>ThesisGuard</span>
        </Link>

        <nav aria-label="Account" className="sidenav">
          <NavLink to="/" end className={link}>
            <span>My theses</span>
          </NavLink>
        </nav>

        {base && (
          <nav aria-label="Thesis sections" className="sidenav">
            <span className="sidenav__label">This thesis</span>
            <NavLink to={base} end className={link}>
              <span>Overview</span>
            </NavLink>
            <NavLink to={`${base}/literature`} className={link}>
              <span>Literature</span>
            </NavLink>
            <NavLink to={`${base}/viva`} className={link}>
              <span>Defence Room</span>
            </NavLink>
          </nav>
        )}

        <div className="sidebar__account">
          <span className="sidebar__user">{user?.email}</span>
          <button type="button" className="button button--small" onClick={logout}>
            <span>Sign out</span>
          </button>
        </div>
      </aside>

      <div className="content">
        <main id="main" className="main" tabIndex={-1}>
          {demo && (
            <div className="demo-banner" role="status">
              <strong>Demo mode</strong>, no API key needed. The AI answers are pre-written for the sample thesis, so
              other theses only get basic results. Add a Groq key to <code>.env</code> for real AI feedback.
            </div>
          )}
          <Outlet />
        </main>
        <footer className="footer">
          ThesisGuard helps you rehearse your defence. AI output can be wrong: always check it against your thesis.
        </footer>
      </div>
    </div>
  );
}
