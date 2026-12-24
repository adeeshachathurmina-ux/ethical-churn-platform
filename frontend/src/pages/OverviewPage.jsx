import { useEffect, useState } from "react";
import { fetchDashboardOverview } from "../api";

export default function OverviewPage({ token, onUnauthorized }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    fetchDashboardOverview(token)
      .then((res) => {
        if (active) setData(res);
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

  if (loading) return <div className="loading-state">Loading SQLite KPIs &amp; model metrics...</div>;
  if (error) return <div className="alert alert-danger">{error}</div>;
  if (!data) return null;

  const bestMetrics = data.metrics_comparison[data.best_model_name];
  const maxAbsWeight = Math.max(
    ...data.global_feature_importance.map((item) => item.abs_weight),
    1
  );

  return (
    <div className="stack">
      <div className="page-header">
        <h1>Customer Churn Overview</h1>
        <p>
          Live SQL aggregations from privacy-masked SQLite records paired with Scikit-learn
          model evaluation metrics.
        </p>
      </div>

      {/* 4 KPI Cards */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Total Customers (SQLite)</div>
          <div className="kpi-value">{data.total_customers.toLocaleString()}</div>
          <div className="kpi-meta">
            {data.retained_customers.toLocaleString()} retained &middot;{" "}
            {data.churned_customers.toLocaleString()} churned
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Overall Churn Rate</div>
          <div className="kpi-value" style={{ color: "var(--danger)" }}>
            {data.churn_rate_pct}%
          </div>
          <div className="kpi-meta">Imbalanced target handled via balanced class weights</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Avg Monthly Charges</div>
          <div className="kpi-value">${data.avg_monthly_charges}</div>
          <div className="kpi-meta">Avg tenure: {data.avg_tenure_months} months</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Active Best Model</div>
          <div className="kpi-value" style={{ fontSize: "22px", color: "var(--primary)" }}>
            {data.best_model_name}
          </div>
          <div className="kpi-meta">
            ROC-AUC: {(bestMetrics.roc_auc * 100).toFixed(1)}% &middot; Recall:{" "}
            {(bestMetrics.recall * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid-2">
        <div className="card">
          <h2>Churn Rate by Contract Type</h2>
          <p className="card-subtitle">
            SQL GROUP BY aggregation (Chi-Square test p &lt; 0.0001 — statistically significant)
          </p>
          <div className="bar-list">
            {data.churn_by_contract.map((row) => {
              const color =
                row.churn_rate >= 30
                  ? "var(--danger)"
                  : row.churn_rate >= 10
                  ? "var(--warning)"
                  : "var(--success)";
              return (
                <div className="bar-row" key={row.contract}>
                  <div className="bar-header">
                    <strong>{row.contract}</strong>
                    <span>
                      <strong>{row.churn_rate}%</strong> ({row.churned}/{row.total})
                    </span>
                  </div>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${Math.min(row.churn_rate * 2, 100)}%`,
                        background: color,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="card">
          <h2>Top Global Churn Drivers</h2>
          <p className="card-subtitle">
            Logistic Regression coefficients (Red = increases churn, Green = helps retain)
          </p>
          <div className="bar-list">
            {data.global_feature_importance.slice(0, 6).map((item) => {
              const isRisk = item.weight > 0;
              const widthPct = Math.round((item.abs_weight / maxAbsWeight) * 100);
              return (
                <div className="bar-row" key={item.feature}>
                  <div className="bar-header">
                    <span>{item.feature}</span>
                    <strong style={{ color: isRisk ? "var(--danger)" : "var(--success)" }}>
                      {item.weight > 0 ? `+${item.weight}` : item.weight}
                    </strong>
                  </div>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${widthPct}%`,
                        background: isRisk ? "var(--danger)" : "var(--success)",
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Model Comparison Table */}
      <div className="card">
        <h2>ML Model Comparison (20% Stratified Test Set)</h2>
        <p className="card-subtitle">
          Both candidates trained with leak-free pipelines and class_weight=&quot;balanced&quot;.
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>ROC-AUC</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(data.metrics_comparison).map(([name, m]) => {
                const isBest = name === data.best_model_name;
                return (
                  <tr key={name}>
                    <td>
                      <strong>{name}</strong>
                    </td>
                    <td>{(m.accuracy * 100).toFixed(2)}%</td>
                    <td>{(m.precision * 100).toFixed(2)}%</td>
                    <td>{(m.recall * 100).toFixed(2)}%</td>
                    <td>{(m.f1_score * 100).toFixed(2)}%</td>
                    <td>
                      <strong>{m.roc_auc.toFixed(4)}</strong>
                    </td>
                    <td>
                      {isBest ? (
                        <span className="badge badge-success">Selected Best</span>
                      ) : (
                        <span className="badge badge-info">Baseline / Explainer</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Privacy-Safe Sample Rows */}
      <div className="card">
        <h2>Privacy-Safe SQLite Records (Sample)</h2>
        <p className="card-subtitle">
          Raw customer IDs are never stored in SQLite &mdash; only SHA-256 hashes and masked display IDs.
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Anonymized DB Key</th>
                <th>Masked ID</th>
                <th>Gender</th>
                <th>Tenure</th>
                <th>Contract</th>
                <th>Monthly ($)</th>
                <th>Churn</th>
              </tr>
            </thead>
            <tbody>
              {data.masked_sample_rows.map((row) => (
                <tr key={row.customer_hash}>
                  <td>
                    <code>{row.customer_hash}</code>
                  </td>
                  <td>
                    <code>{row.masked_customer_id}</code>
                  </td>
                  <td>{row.gender}</td>
                  <td>{row.tenure} mo</td>
                  <td>{row.contract}</td>
                  <td>${row.monthly_charges.toFixed(2)}</td>
                  <td>
                    <span
                      className={`badge ${
                        row.churn === "Yes" ? "badge-danger" : "badge-success"
                      }`}
                    >
                      {row.churn}
                    </span>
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
