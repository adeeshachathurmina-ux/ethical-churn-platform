import { useEffect, useState } from "react";
import { fetchFairnessAudit } from "../api";

function getBadgeClass(status) {
  if (status === "Fair") return "badge-success";
  if (status === "Warning") return "badge-warning";
  return "badge-danger";
}

export default function FairnessPage({ token, onUnauthorized }) {
  const [report, setReport] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    fetchFairnessAudit(token)
      .then((data) => {
        if (active) setReport(data);
      })
      .catch((err) => {
        if (!active) return;
        if (err.status === 401) {
          onUnauthorized();
        } else {
          setError(err.message);
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [token, onUnauthorized]);

  if (loading) return <div className="loading-state">Loading Ethics &amp; Fairness Audit...</div>;
  if (error) return <div className="alert alert-danger">{error}</div>;
  if (!report) return null;

  const exp = report.unawareness_experiment;

  return (
    <div className="stack">
      <div className="page-header">
        <h1>Ethics, Privacy &amp; Algorithmic Fairness Audit</h1>
        <p>
          Auditing <strong>{report.model_audited}</strong> on {report.test_set_size} held-out
          test customers across protected attributes.
        </p>
      </div>

      {/* Gender & SeniorCitizen Side-by-Side Audits */}
      <div className="grid-2">
        {Object.entries(report.audits).map(([attr, info]) => (
          <div className="card" key={attr}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "12px",
              }}
            >
              <h2>Protected Attribute: {attr}</h2>
              <span className={`badge ${getBadgeClass(info.status)}`}>{info.status}</span>
            </div>

            <div className="metric-chips">
              <div className="metric-chip">
                <strong>DP Gap:</strong> {info.demographic_parity_gap_pct}%
              </div>
              <div className="metric-chip">
                <strong>Recall Gap:</strong> {info.equal_opportunity_gap_pct}%
              </div>
              <div className="metric-chip">
                <strong>FPR Gap:</strong> {info.fpr_gap_pct}%
              </div>
              <div className="metric-chip">
                <strong>Chi2 p:</strong> {info.p_value}
              </div>
            </div>

            <div className="bar-list">
              {info.groups.map((g) => (
                <div className="bar-row" key={g.group}>
                  <div className="bar-header">
                    <strong>
                      {g.group} (n={g.count})
                    </strong>
                    <span>
                      Predicted: <strong>{g.predicted_churn_rate_pct}%</strong> &middot; Actual:{" "}
                      {g.actual_churn_rate_pct}% &middot; FPR: {g.false_positive_rate_pct}%
                    </span>
                  </div>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${Math.min(g.predicted_churn_rate_pct, 100)}%`,
                        background:
                          info.status === "Fair" ? "var(--success)" : "var(--danger)",
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>

            <div
              className={`alert ${
                info.status === "Fair" ? "alert-info" : "alert-warning"
              }`}
              style={{ marginTop: "14px", marginBottom: 0 }}
            >
              {info.ethical_note}
            </div>
          </div>
        ))}
      </div>

      {/* Fairness Through Unawareness Experiment */}
      <div className="card">
        <h2>Fairness Through Unawareness Experiment</h2>
        <p className="card-subtitle">
          What happens if we simply delete <code>gender</code> and{" "}
          <code>SeniorCitizen</code> columns before training?
        </p>
        <div className="grid-2" style={{ marginBottom: "14px" }}>
          <div className="kpi-card">
            <div className="kpi-label">Full Model Senior Parity Gap</div>
            <div className="kpi-value" style={{ color: "var(--danger)" }}>
              {exp.full_model_senior_parity_gap_pct}%
            </div>
            <div className="kpi-meta">Trained with demographic columns included</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Blind Model Senior Parity Gap</div>
            <div className="kpi-value" style={{ color: "var(--warning)" }}>
              {exp.blind_model_senior_parity_gap_pct}%
            </div>
            <div className="kpi-meta">Trained with gender &amp; SeniorCitizen removed</div>
          </div>
        </div>
        <div className="alert alert-info" style={{ marginBottom: 0 }}>
          <strong>Key Ethics Takeaway:</strong> {exp.takeaway}
        </div>
      </div>

      {/* PII Masking Before vs After */}
      <div className="card">
        <h2>PII Data Masking &amp; Anonymization Pipeline</h2>
        <p className="card-subtitle">
          Demonstrating PDPA / GDPR privacy protection before records enter SQLite storage.
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Raw Sample ID (Never Stored)</th>
                <th>Masked UI Display ID</th>
                <th>Irreversible SHA-256 DB Key</th>
              </tr>
            </thead>
            <tbody>
              {report.pii_masking_preview.map((row) => (
                <tr key={row.stored_db_hash}>
                  <td>
                    <code>{row.raw_sample}</code>
                  </td>
                  <td>
                    <code>{row.masked_display_id}</code>
                  </td>
                  <td>
                    <code>{row.stored_db_hash}</code>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
