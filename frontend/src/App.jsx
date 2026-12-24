import { useCallback, useState } from "react";
import "./App.css";
import FairnessPage from "./pages/FairnessPage";
import LoginPage from "./pages/LoginPage";
import OverviewPage from "./pages/OverviewPage";
import PredictPage from "./pages/PredictPage";

const TOKEN_KEY = "ethical_churn_token";
const USER_KEY = "ethical_churn_user";

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) || "");
  const [user, setUser] = useState(() => {
    try {
      const raw = localStorage.getItem(USER_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });
  const [activeTab, setActiveTab] = useState("overview");

  function handleLoginSuccess(newToken, newUser) {
    localStorage.setItem(TOKEN_KEY, newToken);
    localStorage.setItem(USER_KEY, JSON.stringify(newUser));
    setToken(newToken);
    setUser(newUser);
    setActiveTab("overview");
  }

  const handleLogout = useCallback(() => {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
    setToken("");
    setUser(null);
  }, []);

  if (!token) {
    return <LoginPage onLoginSuccess={handleLoginSuccess} />;
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">EC</div>
          <div>
            <div className="brand-title">Ethical Churn Platform</div>
            <div className="brand-sub">NSBM BSc (Hons) Data Science</div>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Main navigation">
          <button
            type="button"
            className={`nav-tab ${activeTab === "overview" ? "active" : ""}`}
            onClick={() => setActiveTab("overview")}
          >
            Overview
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "predict" ? "active" : ""}`}
            onClick={() => setActiveTab("predict")}
          >
            Churn Predictor
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "fairness" ? "active" : ""}`}
            onClick={() => setActiveTab("fairness")}
          >
            Ethics &amp; Fairness
          </button>
        </nav>

        <div className="user-actions">
          <span className="user-pill">
            {user?.username || "analyst"} ({user?.role || "analyst"})
          </span>
          <button type="button" className="btn-outline" onClick={handleLogout}>
            Sign Out
          </button>
        </div>
      </header>

      <main className="main-content">
        {activeTab === "overview" && (
          <OverviewPage token={token} onUnauthorized={handleLogout} />
        )}
        {activeTab === "predict" && (
          <PredictPage token={token} onUnauthorized={handleLogout} />
        )}
        {activeTab === "fairness" && (
          <FairnessPage token={token} onUnauthorized={handleLogout} />
        )}
      </main>
    </div>
  );
}
