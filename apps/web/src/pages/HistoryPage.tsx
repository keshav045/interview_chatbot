import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";

export function HistoryPage() {
  const queryClient = useQueryClient();
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<unknown>(null);

  const historyQuery = useQuery({
    queryKey: ["interviews-history"],
    queryFn: () => api.listInterviews(1, 30),
  });

  async function handleDelete(id: string) {
    setDeletingId(id);
    setActionError(null);
    try {
      await api.deleteInterview(id);
      await queryClient.invalidateQueries({ queryKey: ["interviews-history"] });
    } catch (err) {
      setActionError(err);
    } finally {
      setDeletingId(null);
    }
  }

  const items = historyQuery.data?.items || [];
  const trendData = [...items]
    .reverse()
    .filter((it) => typeof it.overall_score === "number")
    .map((it, idx) => ({
      session: `#${idx + 1} (${it.role})`,
      score: Math.round(it.overall_score || 0),
    }));

  return (
    <div>
      <div className="row-between" style={{ marginBottom: "1rem" }}>
        <h1 style={{ margin: 0 }}>Interview History</h1>
        <Link to="/new" className="btn btn-primary">
          Start New Interview
        </Link>
      </div>

      <ErrorBanner error={actionError || historyQuery.error} />

      <section className="card" aria-labelledby="trend-heading">
        <h2 id="trend-heading" style={{ marginTop: 0 }}>Role-Fit Score Trend</h2>
        {trendData.length > 0 ? (
          <div style={{ width: "100%", height: "230px" }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={trendData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="session" />
                <YAxis domain={[0, 100]} />
                <Tooltip />
                <Area type="monotone" dataKey="score" stroke="#0284c7" fill="#bae6fd" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p className="muted" style={{ margin: 0 }}>
            Complete at least one interview to visualize your role-fit score trend.
          </p>
        )}
      </section>

      <section className="card" aria-labelledby="sessions-heading">
        <h2 id="sessions-heading" style={{ marginTop: 0 }}>Past Interviews</h2>
        {historyQuery.isLoading ? (
          <p role="status">Loading history...</p>
        ) : items.length === 0 ? (
          <p className="muted">No interviews recorded yet.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Role</th>
                  <th>Level</th>
                  <th>Mode</th>
                  <th>Status</th>
                  <th>Score</th>
                  <th>Started</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {items.map((item) => (
                  <tr key={item.interview_id}>
                    <td>{item.role}</td>
                    <td>{item.level}</td>
                    <td>{item.mode}</td>
                    <td>
                      <span
                        className={`badge ${
                          item.status === "done"
                            ? "badge-success"
                            : item.status === "scoring"
                              ? "badge-warning"
                              : "badge-info"
                        }`}
                      >
                        {item.status}
                      </span>
                    </td>
                    <td>
                      {typeof item.overall_score === "number"
                        ? `${Math.round(item.overall_score)} / 100`
                        : "Pending"}
                    </td>
                    <td>{new Date(item.started_at).toLocaleString()}</td>
                    <td style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                      {item.status === "done" ? (
                        <Link to={`/report/${item.interview_id}`} className="btn btn-secondary btn-sm">
                          View Report
                        </Link>
                      ) : item.status === "scoring" ? (
                        <Link to={`/processing/${item.interview_id}`} className="btn btn-secondary btn-sm">
                          Check Status
                        </Link>
                      ) : (
                        <Link to={`/interview/${item.interview_id}`} className="btn btn-secondary btn-sm">
                          Resume
                        </Link>
                      )}
                      <button
                        type="button"
                        className="btn btn-danger btn-sm"
                        disabled={deletingId === item.interview_id}
                        onClick={() => void handleDelete(item.interview_id)}
                      >
                        {deletingId === item.interview_id ? "Deleting..." : "Delete"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
