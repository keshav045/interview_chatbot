import { FormEvent, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";
import { loadSession, saveSession } from "../lib/auth";

export function LandingPage() {
  const navigate = useNavigate();
  const existing = loadSession();

  const [authTab, setAuthTab] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    if (existing) {
      navigate("/new", { replace: true });
    }
  }, [existing, navigate]);

  async function handleSubmit(evt: FormEvent) {
    evt.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res =
        authTab === "login"
          ? await api.login(email.trim(), password)
          : await api.register(email.trim(), password);
      saveSession({
        token: res.access_token,
        userId: res.user_id,
        isGuest: res.is_guest,
      });
      navigate("/new");
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  }

  async function handleGuest() {
    setLoading(true);
    setError(null);
    try {
      const res = await api.guest();
      saveSession({
        token: res.access_token,
        userId: res.user_id,
        isGuest: res.is_guest,
      });
      navigate("/new");
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid-2" style={{ alignItems: "start", marginTop: "1rem" }}>
      <section className="card">
        <span className="badge badge-info">Resume-Grounded Practice</span>
        <h1 style={{ fontSize: "1.8rem", margin: "0.75rem 0 0.5rem" }}>
          Practice technical and voice interviews built around your resume.
        </h1>
        <p className="muted" style={{ marginBottom: "1rem" }}>
          Upload your PDF or DOCX resume, review extracted skills and projects, run a realistic text
          or voice mock interview with dynamic follow-ups, and receive a multi-page report anchored in
          verbatim answer quotes plus a 7-day coaching plan.
        </p>

        <div className="banner banner-info">
          <strong>Privacy-first design:</strong> Local mode keeps resumes, transcripts, and scores on
          your machine. Raw audio is deleted right after transcription unless you opt in.
        </div>

        <h2 style={{ fontSize: "1.05rem", marginTop: "1.1rem" }}>What is included</h2>
        <ul style={{ paddingLeft: "1.2rem", margin: "0.5rem 0" }}>
          <li>Tailored resume questions referencing your actual projects</li>
          <li>Voice delivery analysis (pace, filler rate, pauses, hedge rate)</li>
          <li>Multi-run rubric judge with exact verbatim evidence quotes</li>
          <li>Downloadable PDF report and 7-day measurable improvement plan</li>
        </ul>
      </section>

      <section className="card" aria-labelledby="auth-heading">
        <h2 id="auth-heading" style={{ marginTop: 0 }}>Start Practicing</h2>
        <div style={{ display: "flex", gap: "0.5rem", marginBottom: "1rem" }}>
          <button
            type="button"
            className={`btn btn-sm ${authTab === "login" ? "btn-primary" : "btn-secondary"}`}
            onClick={() => {
              setAuthTab("login");
              setError(null);
            }}
          >
            Sign In
          </button>
          <button
            type="button"
            className={`btn btn-sm ${authTab === "register" ? "btn-primary" : "btn-secondary"}`}
            onClick={() => {
              setAuthTab("register");
              setError(null);
            }}
          >
            Create Account
          </button>
        </div>

        <ErrorBanner error={error} />

        <form onSubmit={handleSubmit}>
          <div className="field">
            <label htmlFor="auth-email">Email address</label>
            <input
              id="auth-email"
              type="email"
              required
              className="input"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="candidate@example.com"
              autoComplete="email"
            />
          </div>
          <div className="field">
            <label htmlFor="auth-password">Password (min 8 chars)</label>
            <input
              id="auth-password"
              type="password"
              required
              minLength={8}
              className="input"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete={authTab === "login" ? "current-password" : "new-password"}
            />
          </div>
          <button type="submit" className="btn btn-primary" style={{ width: "100%" }} disabled={loading}>
            {loading ? "Authenticating..." : authTab === "login" ? "Sign In" : "Create Account"}
          </button>
        </form>

        <div style={{ margin: "1rem 0", textAlign: "center" }} className="muted">
          or
        </div>

        <button
          type="button"
          className="btn btn-secondary"
          style={{ width: "100%" }}
          onClick={handleGuest}
          disabled={loading}
        >
          Continue as Guest
        </button>
      </section>
    </div>
  );
}
