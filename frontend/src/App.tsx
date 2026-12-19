import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import type { ReactNode } from "react";
import { useAuth } from "./auth/AuthContext";
import { Layout } from "./components/Layout";
import { Spinner } from "./components/ui";
import { AuthPage } from "./pages/AuthPage";
import { DocumentsPage } from "./pages/DocumentsPage";
import { DocumentLayout } from "./pages/document/DocumentLayout";
import { OverviewTab } from "./pages/document/OverviewTab";
import { LiteratureTab } from "./pages/document/LiteratureTab";
import { VivaTab } from "./pages/document/VivaTab";
import { VivaSessionPage } from "./pages/document/VivaSessionPage";
import { ReportPage } from "./pages/document/ReportPage";

function RequireAuth({ children }: { children: ReactNode }) {
  const { user, ready } = useAuth();
  const location = useLocation();
  if (!ready) return <Spinner label="Checking your session…" />;
  if (!user) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  return <>{children}</>;
}

export function App() {
  return (
    <Routes>
      <Route path="/login" element={<AuthPage mode="login" />} />
      <Route path="/register" element={<AuthPage mode="register" />} />
      <Route
        element={
          <RequireAuth>
            <Layout />
          </RequireAuth>
        }
      >
        <Route index element={<DocumentsPage />} />
        <Route path="documents/:documentId" element={<DocumentLayout />}>
          <Route index element={<OverviewTab />} />
          {/* Analysis and questions are prepared from the Overview tab; old links land there. */}
          <Route path="analysis" element={<Navigate to=".." relative="path" replace />} />
          <Route path="literature" element={<LiteratureTab />} />
          <Route path="questions" element={<Navigate to=".." relative="path" replace />} />
          <Route path="viva" element={<VivaTab />} />
          <Route path="viva/:sessionId" element={<VivaSessionPage />} />
          <Route path="viva/:sessionId/report" element={<ReportPage />} />
        </Route>
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
