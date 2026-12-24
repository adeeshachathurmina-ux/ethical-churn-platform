"""
Step 3B: Ethical AI & Algorithmic Fairness Audit
Modules applied:
  - Ethics in Data Science (Demographic Parity, Equal Opportunity, FPR Parity, Unawareness Trap)
  - Statistics for Data Science (Chi-Square Significance Test on Model Predictions)
"""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.train_model import (
    CATEGORICAL_FEATURES,
    DEFAULT_CSV_PATH,
    DEFAULT_MODEL_PATH,
    NUMERIC_FEATURES,
    build_preprocessor,
    load_and_prepare_data,
    load_or_train_model,
)

PROTECTED_ATTRIBUTES = ["gender", "SeniorCitizen"]


def _false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute FPR = FP / (FP + TN): fraction of loyal customers wrongly flagged as Churn."""
    negatives = y_true == 0
    if int(negatives.sum()) == 0:
        return 0.0
    false_positives = int(((y_true == 0) & (y_pred == 1)).sum())
    return false_positives / int(negatives.sum())


def _audit_single_attribute(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    attribute: str,
) -> Dict[str, Any]:
    """Compute subgroup fairness metrics and Chi-Square independence test for one attribute."""
    groups: List[Dict[str, Any]] = []
    attr_series = X_test[attribute].astype(str)

    for group_value in sorted(attr_series.unique()):
        mask = (attr_series == group_value).to_numpy()
        y_t = y_test.to_numpy()[mask]
        y_p = y_pred[mask]

        actual_rate = float(y_t.mean()) * 100
        predicted_rate = float(y_p.mean()) * 100
        acc = float(accuracy_score(y_t, y_p)) * 100
        rec = float(recall_score(y_t, y_p, zero_division=0)) * 100
        fpr = _false_positive_rate(y_t, y_p) * 100

        label = group_value
        if attribute == "SeniorCitizen":
            label = "Senior Citizen" if group_value == "Yes" else "Non-Senior"

        groups.append(
            {
                "group": label,
                "count": int(mask.sum()),
                "actual_churn_rate_pct": round(actual_rate, 2),
                "predicted_churn_rate_pct": round(predicted_rate, 2),
                "accuracy_pct": round(acc, 2),
                "recall_pct": round(rec, 2),
                "false_positive_rate_pct": round(fpr, 2),
            }
        )

    pred_rates = [g["predicted_churn_rate_pct"] for g in groups]
    recalls = [g["recall_pct"] for g in groups]
    fprs = [g["false_positive_rate_pct"] for g in groups]

    dp_gap = round(max(pred_rates) - min(pred_rates), 2)
    eo_gap = round(max(recalls) - min(recalls), 2)
    fpr_gap = round(max(fprs) - min(fprs), 2)

    # Chi-Square test: Are model predictions statistically dependent on this demographic group?
    ct = pd.crosstab(attr_series.to_numpy(), y_pred)
    if ct.shape[1] == 2:
        chi2_stat, p_value, _, _ = stats.chi2_contingency(ct)
    else:
        chi2_stat, p_value = 0.0, 1.0

    if dp_gap <= 10.0:
        status = "Fair"
        ethical_note = (
            f"Demographic Parity gap is low ({dp_gap}%). The model treats {attribute} groups evenly."
        )
    elif dp_gap <= 20.0:
        status = "Warning"
        ethical_note = (
            f"Moderate Demographic Parity gap ({dp_gap}%). Monitor predictions for {attribute} groups."
        )
    else:
        status = "Bias Alert"
        ethical_note = (
            f"Large Demographic Parity gap ({dp_gap}%) detected for {attribute}. "
            "Historical churn disparity causes higher risk flagging; use predictions only for "
            "supportive retention offers (discounts/support), never punitive pricing."
        )

    return {
        "attribute": attribute,
        "status": status,
        "demographic_parity_gap_pct": dp_gap,
        "equal_opportunity_gap_pct": eo_gap,
        "fpr_gap_pct": fpr_gap,
        "chi2_statistic": round(float(chi2_stat), 4),
        "p_value": round(float(p_value), 6),
        "statistically_significant": bool(p_value < 0.05),
        "ethical_note": ethical_note,
        "groups": groups,
    }


def _evaluate_unawareness_comparison(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    full_senior_gap: float,
) -> Dict[str, Any]:
    """
    Demonstrate 'Fairness Through Unawareness':
    Train a model with gender & SeniorCitizen REMOVED and measure whether the SeniorCitizen
    parity gap disappears or persists through proxy features (Contract, MonthlyCharges, etc.).
    """
    blind_cat_cols = [c for c in CATEGORICAL_FEATURES if c not in PROTECTED_ATTRIBUTES]
    blind_cols = NUMERIC_FEATURES + blind_cat_cols

    blind_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, blind_cat_cols)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=42
                ),
            ),
        ]
    )
    blind_pipeline.fit(X_train[blind_cols], y_train)
    blind_preds = blind_pipeline.predict(X_test[blind_cols])

    blind_senior_audit = _audit_single_attribute(
        X_test, y_test, blind_preds, "SeniorCitizen"
    )
    blind_senior_gap = blind_senior_audit["demographic_parity_gap_pct"]

    return {
        "full_model_senior_parity_gap_pct": full_senior_gap,
        "blind_model_senior_parity_gap_pct": blind_senior_gap,
        "gap_reduction_pct": round(full_senior_gap - blind_senior_gap, 2),
        "takeaway": (
            "Removing gender and SeniorCitizen columns alone does not eliminate the disparity "
            f"(gap changes from {full_senior_gap}% to {blind_senior_gap}%) because correlated "
            "proxy features like Contract, MonthlyCharges, and Dependents still encode age patterns."
        ),
    }


def run_fairness_audit(
    csv_path: Path = DEFAULT_CSV_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Dict[str, Any]:
    """Run the complete Ethical AI Fairness Audit on the held-out 20% test set."""
    X, y = load_and_prepare_data(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    bundle = load_or_train_model(model_path=model_path, csv_path=csv_path)
    model = bundle["model"]
    y_pred = model.predict(X_test)

    audits = {
        attr: _audit_single_attribute(X_test, y_test, y_pred, attr)
        for attr in PROTECTED_ATTRIBUTES
    }

    unawareness = _evaluate_unawareness_comparison(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        full_senior_gap=audits["SeniorCitizen"]["demographic_parity_gap_pct"],
    )

    return {
        "model_audited": bundle["best_model_name"],
        "test_set_size": int(len(X_test)),
        "audits": audits,
        "unawareness_experiment": unawareness,
    }


if __name__ == "__main__":
    print("=" * 68)
    print("STEP 3B: ETHICAL AI & ALGORITHMIC FAIRNESS AUDIT REPORT")
    print("=" * 68)
    report = run_fairness_audit()
    print(f"Model Audited: {report['model_audited']} (Test Set: {report['test_set_size']} rows)\n")

    for attr, info in report["audits"].items():
        print(f"[{attr}] Status: {info['status']} | DP Gap: {info['demographic_parity_gap_pct']}% "
              f"| EO Gap: {info['equal_opportunity_gap_pct']}% | FPR Gap: {info['fpr_gap_pct']}% "
              f"| Chi2 p = {info['p_value']}")
        for g in info["groups"]:
            print(
                f"    - {g['group']:16s} (n={g['count']:4d}) | Actual: {g['actual_churn_rate_pct']:5.2f}% "
                f"| Predicted: {g['predicted_churn_rate_pct']:5.2f}% | Recall: {g['recall_pct']:5.2f}% "
                f"| FPR: {g['false_positive_rate_pct']:5.2f}%"
            )
        print(f"    Note: {info['ethical_note']}\n")

    exp = report["unawareness_experiment"]
    print("[Fairness Through Unawareness Experiment]")
    print(f"  Full Model Senior Parity Gap : {exp['full_model_senior_parity_gap_pct']}%")
    print(f"  Blind Model Senior Parity Gap: {exp['blind_model_senior_parity_gap_pct']}%")
    print(f"  Takeaway: {exp['takeaway']}")
    print("=" * 68)
