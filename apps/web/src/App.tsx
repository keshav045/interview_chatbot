import { Navigate, Route, Routes } from "react-router-dom";
import type { ReactNode } from "react";
import { Layout } from "./components/Layout";
import { loadSession } from "./lib/auth";
import { HistoryPage } from "./pages/HistoryPage";
import { InterviewRoomPage } from "./pages/InterviewRoomPage";
import { LandingPage } from "./pages/LandingPage";
import { NewInterviewPage } from "./pages/NewInterviewPage";
import { ProcessingPage } from "./pages/ProcessingPage";
import { ReportPage } from "./pages/ReportPage";
import { SettingsPage } from "./pages/SettingsPage";

function RequireAuth({ children }: { children: ReactNode }) {
  const session = loadSession();
  if (!session) {
    return <Navigate to="/" replace />;
  }
  return <>{children}</>;
}

export default function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route
          path="/new"
          element={
            <RequireAuth>
              <NewInterviewPage />
            </RequireAuth>
          }
        />
        <Route
          path="/interview/:interviewId"
          element={
            <RequireAuth>
              <InterviewRoomPage />
            </RequireAuth>
          }
        />
        <Route
          path="/processing/:interviewId"
          element={
            <RequireAuth>
              <ProcessingPage />
            </RequireAuth>
          }
        />
        <Route
          path="/report/:interviewId"
          element={
            <RequireAuth>
              <ReportPage />
            </RequireAuth>
          }
        />
        <Route
          path="/history"
          element={
            <RequireAuth>
              <HistoryPage />
            </RequireAuth>
          }
        />
        <Route
          path="/settings"
          element={
            <RequireAuth>
              <SettingsPage />
            </RequireAuth>
          }
        />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  );
}
