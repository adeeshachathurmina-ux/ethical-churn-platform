import { useCallback, useEffect, useState } from "react";
import { fetchRecentPredictions, predictCustomer } from "../api";

const HIGH_RISK_PRESET = {
  gender: "Female",
  SeniorCitizen: 1,
  Partner: "No",
  Dependents: "No",
  tenure: 2,
  Contract: "Month-to-month",
  InternetService: "Fiber optic",
  OnlineSecurity: "No",
  TechSupport: "No",
  PaymentMethod: "Electronic check",
  MonthlyCharges: 94.5,
};

const LOYAL_PRESET = {
  gender: "Male",
  SeniorCitizen: 0,
  Partner: "Yes",
  Dependents: "Yes",
  tenure: 60,
  Contract: "Two year",
  InternetService: "DSL",
  OnlineSecurity: "Yes",
  TechSupport: "Yes",
  PaymentMethod: "Bank transfer (automatic)",
  MonthlyCharges: 48.0,
};

export default function PredictPage({ token, onUnauthorized }) {
  const [form, setForm] = useState(HIGH_RISK_PRESET);
  const [result, setResult] = useState(null);
  const [logs, setLogs] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadLogs = useCallback(async () => {
    try {
      const data = await fetchRecentPredictions(token, 8);
      setLogs(data.logs || []);
    } catch (err) {
      if (err.status === 401) onUnauthorized();
    }
  }, [token, onUnauthorized]);

  useEffect(() => {
    loadLogs();
  }, [loadLogs]);

  function updateField(field, value) {
    setForm((prev) => ({ ...prev, [field]: value }));
  }

  async function handlePredict(e) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const payload = {
        ...form,
        SeniorCitizen: Number(form.SeniorCitizen),
        tenure: Number(form.tenure),
        MonthlyCharges: Number(form.MonthlyCharges),
      };
      const res = await predictCustomer(token, payload);
      setResult(res);
      await loadLogs();
    } catch (err) {
      if (err.status === 401) {
        onUnauthorized();
      } else {
        setError(err.message);
      }
    } finally {
      setLoading(false);
    }
  }

  const riskColor =
    result?.risk_level === "High"
      ? "var(--danger)"
      : result?.risk_level === "Medium"
      ? "var(--warning)"
      : "var(--success)";

  const radius = 58;
  const circumference = 2 * Math.PI * radius;
  const progressOffset = result
    ? circumference - (result.churn_percentage / 100) * circumference
    : circumference;

  return (
    <div className="stack">
      <div className="page-header">
        <h1>Live Customer Churn Predictor</h1>
        <p>
          Estimate churn risk with Top 3 explainable AI reasons and automatically record each
          assessment in SQLite audit logs.
        </p>
      </div>

      {error && <div className="alert alert-danger">{error}</div>}

      <div className="grid-2">
        {/* Input Form */}
        <div className="card">
          <h2>Customer Profile</h2>
          <p className="card-subtitle">Enter details or load a quick preset scenario.</p>

          <div className="preset-row">
            <button
              type="button"
              className="btn-outline"
              onClick={() => setForm(HIGH_RISK_PRESET)}
            >
              Load High-Risk Sample
            </button>
            <button
              type="button"
              className="btn-outline"
              onClick={() => setForm(LOYAL_PRESET)}
            >
              Load Loyal Sample
            </button>
          </div>

          <form onSubmit={handlePredict}>
            <div className="form-grid">
              <div className="form-group">
                <label htmlFor="contract">Contract</label>
                <select
                  id="contract"
                  value={form.Contract}
                  onChange={(e) => updateField("Contract", e.target.value)}
                >
                  <option value="Month-to-month">Month-to-month</option>
                  <option value="One year">One year</option>
                  <option value="Two year">Two year</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="tenure">Tenure (Months)</label>
                <input
                  id="tenure"
                  type="number"
                  min={0}
                  max={100}
                  value={form.tenure}
                  onChange={(e) => updateField("tenure", e.target.value)}
                  required
                />
              </div>

              <div className="form-group">
                <label htmlFor="monthly">Monthly Charges ($)</label>
                <input
                  id="monthly"
                  type="number"
                  step="0.5"
                  min={1}
                  max={500}
                  value={form.MonthlyCharges}
                  onChange={(e) => updateField("MonthlyCharges", e.target.value)}
                  required
                />
              </div>

              <div className="form-group">
                <label htmlFor="internet">Internet Service</label>
                <select
                  id="internet"
                  value={form.InternetService}
                  onChange={(e) => updateField("InternetService", e.target.value)}
                >
                  <option value="Fiber optic">Fiber optic</option>
                  <option value="DSL">DSL</option>
                  <option value="No">No</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="security">Online Security</label>
                <select
                  id="security"
                  value={form.OnlineSecurity}
                  onChange={(e) => updateField("OnlineSecurity", e.target.value)}
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="support">Tech Support</label>
                <select
                  id="support"
                  value={form.TechSupport}
                  onChange={(e) => updateField("TechSupport", e.target.value)}
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="payment">Payment Method</label>
                <select
                  id="payment"
                  value={form.PaymentMethod}
                  onChange={(e) => updateField("PaymentMethod", e.target.value)}
                >
                  <option value="Electronic check">Electronic check</option>
                  <option value="Mailed check">Mailed check</option>
                  <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                  <option value="Credit card (automatic)">Credit card (automatic)</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="gender">Gender</label>
                <select
                  id="gender"
                  value={form.gender}
                  onChange={(e) => updateField("gender", e.target.value)}
                >
                  <option value="Female">Female</option>
                  <option value="Male">Male</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="senior">Senior Citizen</label>
                <select
                  id="senior"
                  value={form.SeniorCitizen}
                  onChange={(e) => updateField("SeniorCitizen", Number(e.target.value))}
                >
                  <option value={0}>No (0)</option>
                  <option value={1}>Yes (1)</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="partner">Partner</label>
                <select
                  id="partner"
                  value={form.Partner}
                  onChange={(e) => updateField("Partner", e.target.value)}
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="dependents">Dependents</label>
                <select
                  id="dependents"
                  value={form.Dependents}
                  onChange={(e) => updateField("Dependents", e.target.value)}
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                </select>
              </div>
            </div>

            <button
              type="submit"
              className="btn-primary"
              style={{ width: "100%", marginTop: "8px" }}
              disabled={loading}
            >
              {loading ? "Calculating Churn Risk..." : "Predict Churn Risk"}
            </button>
          </form>
        </div>

        {/* Result & Explainability */}
        <div className="card">
          <h2>Prediction &amp; Explainable AI</h2>
          <p className="card-subtitle">
            Probability gauge + exact log-odds feature attribution (Top 3 factors).
          </p>

          {!result ? (
            <div className="loading-state">
              Submit the customer form to run a live FastAPI ML prediction.
            </div>
          ) : (
            <div>
              <div className="gauge-box">
                <svg width="150" height="150" viewBox="0 0 150 150">
                  <circle
                    cx="75"
                    cy="75"
                    r={radius}
                    fill="none"
                    stroke="#e2e8f0"
                    strokeWidth="12"
                  />
                  <circle
                    cx="75"
                    cy="75"
                    r={radius}
                    fill="none"
                    stroke={riskColor}
                    strokeWidth="12"
                    strokeLinecap="round"
                    strokeDasharray={circumference}
                    strokeDashoffset={progressOffset}
                    transform="rotate(-90 75 75)"
                  />
                  <text
                    x="75"
                    y="72"
                    textAnchor="middle"
                    fontSize="26"
                    fontWeight="700"
                    fill="#0f172a"
                  >
                    {result.churn_percentage}%
                  </text>
                  <text
                    x="75"
                    y="94"
                    textAnchor="middle"
                    fontSize="12"
                    fontWeight="600"
                    fill="#64748b"
                  >
                    CHURN RISK
                  </text>
                </svg>

                <div style={{ display: "flex", gap: "8px", marginTop: "6px" }}>
                  <span
                    className={`badge ${
                      result.risk_level === "High"
                        ? "badge-danger"
                        : result.risk_level === "Medium"
                        ? "badge-warning"
                        : "badge-success"
                    }`}
                  >
                    {result.risk_level} Risk
                  </span>
                  <span className="badge badge-info">Model: {result.model_used}</span>
                  <span className="badge badge-info">Audit Log #{result.log_id}</span>
                </div>
              </div>

              <h3 style={{ margin: "6px 0 4px", fontSize: "14px" }}>
                Top 3 Contributing Factors
              </h3>
              <ul className="reason-list">
                {result.feature_contributions.map((item) => (
                  <li className="reason-item" key={item.feature}>
                    <span>{item.reason}</span>
                    <strong
                      style={{
                        color: item.contribution > 0 ? "var(--danger)" : "var(--success)",
                      }}
                    >
                      {item.contribution > 0 ? `+${item.contribution}` : item.contribution}
                    </strong>
                  </li>
                ))}
              </ul>

              <div className="alert alert-info" style={{ marginTop: "14px", marginBottom: 0 }}>
                <strong>Ethical Action Policy:</strong>{" "}
                {result.risk_level === "High"
                  ? "Offer proactive loyalty discount, annual contract upgrade, or free tech support onboarding."
                  : result.risk_level === "Medium"
                  ? "Schedule a friendly satisfaction check-in and highlight bundle benefits."
                  : "Customer shows strong retention signals — maintain standard service quality."}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Audit Logs from SQLite */}
      <div className="card">
        <h2>Recent Prediction Audit Logs (SQLite)</h2>
        <p className="card-subtitle">
          Every live prediction is persisted to the <code>prediction_logs</code> table for governance.
        </p>
        {logs.length === 0 ? (
          <p className="card-subtitle" style={{ marginBottom: 0 }}>
            No predictions logged yet. Run your first prediction above!
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Analyst</th>
                  <th>Contract</th>
                  <th>Tenure</th>
                  <th>Monthly</th>
                  <th>Probability</th>
                  <th>Risk</th>
                  <th>Top Driver</th>
                </tr>
              </thead>
              <tbody>
                {logs.map((log) => (
                  <tr key={log.id}>
                    <td>#{log.id}</td>
                    <td>{log.predicted_by}</td>
                    <td>{log.contract}</td>
                    <td>{log.tenure} mo</td>
                    <td>${log.monthly_charges.toFixed(2)}</td>
                    <td>{(log.churn_probability * 100).toFixed(1)}%</td>
                    <td>
                      <span
                        className={`badge ${
                          log.risk_level === "High"
                            ? "badge-danger"
                            : log.risk_level === "Medium"
                            ? "badge-warning"
                            : "badge-success"
                        }`}
                      >
                        {log.risk_level}
                      </span>
                    </td>
                    <td>{log.top_reasons[0]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
