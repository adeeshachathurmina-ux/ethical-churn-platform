import { useState } from "react";
import { loginUser } from "../api";

export default function LoginPage({ onLoginSuccess }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const data = await loginUser(username.trim(), password);
      onLoginSuccess(data.access_token, data.user);
    } catch (err) {
      setError(err.message || "Login failed.");
    } finally {
      setLoading(false);
    }
  }

  function fillDemoAnalyst() {
    setUsername("analyst");
    setPassword("nsbm2026");
    setError("");
  }

  return (
    <div className="login-wrapper">
      <div className="login-card">
        <div className="login-header">
          <div className="brand-mark">EC</div>
          <h1>Ethical Churn Platform</h1>
          <p>Sign in to access analytics, predictions &amp; fairness audits</p>
        </div>

        {error && <div className="alert alert-danger">{error}</div>}

        <form onSubmit={handleSubmit}>
          <div className="form-group">
            <label htmlFor="username">Username</label>
            <input
              id="username"
              type="text"
              placeholder="e.g. analyst"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              required
            />
          </div>

          <div className="form-group">
            <label htmlFor="password">Password</label>
            <input
              id="password"
              type="password"
              placeholder="Enter your password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
          </div>

          <button
            type="submit"
            className="btn-primary"
            style={{ width: "100%", marginBottom: "10px" }}
            disabled={loading}
          >
            {loading ? "Signing in..." : "Sign In"}
          </button>

          <button
            type="button"
            className="btn-outline"
            style={{ width: "100%" }}
            onClick={fillDemoAnalyst}
          >
            Fill Demo Analyst (analyst / nsbm2026)
          </button>
        </form>

        <div className="alert alert-info" style={{ marginTop: "18px", marginBottom: 0 }}>
          <strong>Security Note:</strong> Passwords are verified against salted{" "}
          <code>PBKDF2-SHA256</code> hashes in SQLite and authenticated via signed{" "}
          <code>HMAC-SHA256</code> Bearer tokens.
        </div>
      </div>
    </div>
  );
}
