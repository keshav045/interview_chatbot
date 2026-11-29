import { NavLink, useNavigate } from "react-router-dom";
import type { ReactNode } from "react";
import { clearSession, loadSession } from "../lib/auth";

interface LayoutProps {
  children: ReactNode;
}

export function Layout({ children }: LayoutProps) {
  const navigate = useNavigate();
  const session = loadSession();

  function handleSignOut() {
    clearSession();
    navigate("/");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <NavLink to={session ? "/new" : "/"} className="brand">
            <span className="brand-mark" aria-hidden="true">IX</span>
            <span>InterviewX</span>
          </NavLink>
          <nav className="nav-links" aria-label="Main navigation">
            {session ? (
              <>
                <NavLink to="/new" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
                  New Interview
                </NavLink>
                <NavLink to="/history" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
                  History
                </NavLink>
                <NavLink to="/settings" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
                  Settings &amp; Privacy
                </NavLink>
                <button type="button" className="btn btn-secondary btn-sm" onClick={handleSignOut}>
                  Sign Out
                </button>
              </>
            ) : (
              <NavLink to="/" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
                Sign In
              </NavLink>
            )}
          </nav>
        </div>
      </header>

      <main className="main-container">{children}</main>

      <footer className="footer">
        InterviewX - Resume-grounded practice interviews. Practice feedback only; not a hiring decision.
      </footer>
    </div>
  );
}
