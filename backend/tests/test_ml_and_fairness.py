"""
Automated Unit Tests for Step 3 (ML Model Training, Explainability & Fairness Audit)
"""

from pathlib import Path

from src.fairness import run_fairness_audit
from src.train_model import (
    DEFAULT_CSV_PATH,
    predict_customer_churn,
    train_and_evaluate,
)


def test_train_and_evaluate_compares_models_and_achieves_strong_auc(tmp_path: Path) -> None:
    model_file = tmp_path / "test_churn_model.pkl"
    bundle = train_and_evaluate(
        csv_path=DEFAULT_CSV_PATH, model_path=model_file, save_model=True
    )

    assert model_file.exists()
    assert "Logistic Regression" in bundle["metrics_comparison"]
    assert "Random Forest" in bundle["metrics_comparison"]

    best_name = bundle["best_model_name"]
    best_metrics = bundle["metrics_comparison"][best_name]
    assert best_metrics["roc_auc"] >= 0.80
    assert best_metrics["recall"] >= 0.70
    assert len(bundle["global_feature_importance"]) == 10


def test_predict_customer_churn_distinguishes_high_vs_low_risk(tmp_path: Path) -> None:
    model_file = tmp_path / "predict_test.pkl"
    bundle = train_and_evaluate(
        csv_path=DEFAULT_CSV_PATH, model_path=model_file, save_model=True
    )

    high_risk_customer = {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 98.0,
    }
    low_risk_customer = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 65,
        "Contract": "Two year",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 45.0,
    }

    high_pred = predict_customer_churn(high_risk_customer, bundle=bundle)
    low_pred = predict_customer_churn(low_risk_customer, bundle=bundle)

    assert 0.0 <= high_pred["churn_probability"] <= 1.0
    assert 0.0 <= low_pred["churn_probability"] <= 1.0
    assert high_pred["churn_probability"] > low_pred["churn_probability"]
    assert high_pred["risk_level"] == "High"
    assert low_pred["risk_level"] == "Low"
    assert len(high_pred["top_reasons"]) == 3
    assert len(low_pred["top_reasons"]) == 3


def test_fairness_audit_reports_gender_senior_and_unawareness(tmp_path: Path) -> None:
    model_file = tmp_path / "fairness_test.pkl"
    train_and_evaluate(csv_path=DEFAULT_CSV_PATH, model_path=model_file, save_model=True)

    report = run_fairness_audit(csv_path=DEFAULT_CSV_PATH, model_path=model_file)

    assert report["test_set_size"] == 1409
    assert "gender" in report["audits"]
    assert "SeniorCitizen" in report["audits"]
    assert len(report["audits"]["gender"]["groups"]) == 2
    assert len(report["audits"]["SeniorCitizen"]["groups"]) == 2
    assert report["audits"]["gender"]["status"] == "Fair"
    assert "unawareness_experiment" in report
    assert "blind_model_senior_parity_gap_pct" in report["unawareness_experiment"]
