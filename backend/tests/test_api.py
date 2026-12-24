"""
Automated API Integration Tests for Step 4 (FastAPI REST Endpoints)
Uses FastAPI TestClient against an isolated temporary SQLite database.
"""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import main as api_main


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated TestClient using a temporary SQLite DB and model path."""
    test_db = tmp_path / "api_test.db"
    test_model = tmp_path / "api_model.pkl"
    monkeypatch.setattr(api_main, "DB_PATH", test_db)
    monkeypatch.setattr(api_main, "MODEL_PATH", test_model)

    with TestClient(api_main.app) as test_client:
        yield test_client


def _login_headers(client: TestClient) -> dict[str, str]:
    res = client.post(
        "/api/login", json={"username": "analyst", "password": "nsbm2026"}
    )
    assert res.status_code == 200
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_endpoint_is_public(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["customers_in_db"] == 7043
    assert data["model_loaded"] in ("Logistic Regression", "Random Forest")


def test_protected_endpoints_reject_unauthenticated_requests(
    client: TestClient,
) -> None:
    assert client.get("/api/dashboard/overview").status_code == 401
    assert client.get("/api/fairness/audit").status_code == 401
    assert client.get("/api/predictions/recent").status_code == 401


def test_login_valid_and_invalid_credentials(client: TestClient) -> None:
    bad = client.post(
        "/api/login", json={"username": "analyst", "password": "wrong"}
    )
    assert bad.status_code == 401

    good = client.post(
        "/api/login", json={"username": "analyst", "password": "nsbm2026"}
    )
    assert good.status_code == 200
    body = good.json()
    assert body["token_type"] == "bearer"
    assert body["user"] == {"username": "analyst", "role": "analyst"}

    me = client.get(
        "/api/me", headers={"Authorization": f"Bearer {body['access_token']}"}
    )
    assert me.status_code == 200
    assert me.json()["username"] == "analyst"


def test_dashboard_overview_and_fairness_endpoints(client: TestClient) -> None:
    headers = _login_headers(client)

    overview = client.get("/api/dashboard/overview", headers=headers)
    assert overview.status_code == 200
    ov = overview.json()
    assert ov["total_customers"] == 7043
    assert ov["churn_rate_pct"] == 26.54
    assert len(ov["global_feature_importance"]) == 10
    assert "Random Forest" in ov["metrics_comparison"]

    fairness = client.get("/api/fairness/audit", headers=headers)
    assert fairness.status_code == 200
    fa = fairness.json()
    assert fa["audits"]["gender"]["status"] == "Fair"
    assert "SeniorCitizen" in fa["audits"]
    assert "unawareness_experiment" in fa
    assert len(fa["pii_masking_preview"]) == 5


def test_predict_endpoint_logs_to_sqlite(client: TestClient) -> None:
    headers = _login_headers(client)

    payload = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 92.5,
    }
    pred_res = client.post("/api/predict", json=payload, headers=headers)
    assert pred_res.status_code == 200
    pred = pred_res.json()
    assert pred["log_id"] == 1
    assert pred["predicted_by"] == "analyst"
    assert pred["risk_level"] == "High"
    assert len(pred["top_reasons"]) == 3

    logs_res = client.get("/api/predictions/recent?limit=5", headers=headers)
    assert logs_res.status_code == 200
    logs_data = logs_res.json()
    assert logs_data["count"] == 1
    assert logs_data["logs"][0]["risk_level"] == "High"
