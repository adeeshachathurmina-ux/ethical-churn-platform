"""
Step 3A: Machine Learning Pipeline, Model Comparison & Local Explainability
Modules applied:
  - Data Science in Python (Scikit-learn Pipeline, ColumnTransformer, Joblib)
  - Introduction to Data Science (Train/Test Split, Class Imbalance Handling, Model Evaluation)
  - Statistics for Data Science (Logistic Regression Log-Odds Attribution, ROC-AUC)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = BASE_DIR / "data" / "telco_churn.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

DEFAULT_CUSTOMER_INPUT: Dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
}


def load_and_prepare_data(
    csv_path: Path = DEFAULT_CSV_PATH,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load Telco CSV, clean TotalCharges, and return feature DataFrame X and binary target y."""
    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    # Convert SeniorCitizen (0/1) to readable category strings for clean One-Hot Encoding
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna("No")

    X = df[ALL_FEATURES].copy()
    y = (df["Churn"] == "Yes").astype(int)
    return X, y


def build_preprocessor(
    numeric_cols: List[str] = NUMERIC_FEATURES,
    categorical_cols: List[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create a leak-free Scikit-learn ColumnTransformer for scaling and encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )


def evaluate_classifier(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> Dict[str, Any]:
    """Compute core classification metrics and confusion matrix."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _extract_global_feature_importance(lr_pipeline: Pipeline, top_n: int = 10) -> List[Dict[str, Any]]:
    """Extract top global feature weights from Logistic Regression for dashboard visualization."""
    preprocessor = lr_pipeline.named_steps["preprocessor"]
    clf = lr_pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    coefs = clf.coef_[0]

    items = []
    for raw_name, weight in zip(feature_names, coefs):
        clean_name = raw_name.replace("num__", "").replace("cat__", "")
        items.append(
            {
                "feature": clean_name,
                "weight": round(float(weight), 4),
                "abs_weight": round(abs(float(weight)), 4),
                "direction": "Increases Churn Risk" if weight > 0 else "Reduces Churn Risk",
            }
        )

    items.sort(key=lambda x: x["abs_weight"], reverse=True)
    return items[:top_n]


def train_and_evaluate(
    csv_path: Path = DEFAULT_CSV_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    save_model: bool = True,
) -> Dict[str, Any]:
    """
    Train & compare Logistic Regression and Random Forest on an 80/20 stratified split.
    Uses class_weight='balanced' to handle the 73.5% vs 26.5% class imbalance.
    """
    X, y = load_and_prepare_data(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=42
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=8,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    comparison: Dict[str, Dict[str, Any]] = {}
    trained_models: Dict[str, Pipeline] = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        comparison[name] = evaluate_classifier(pipeline, X_test, y_test)
        trained_models[name] = pipeline

    # Select best model by ROC-AUC (overall ranking quality on imbalanced data)
    best_model_name = max(comparison, key=lambda m: comparison[m]["roc_auc"])
    best_model = trained_models[best_model_name]
    lr_explainer = trained_models["Logistic Regression"]
    global_importance = _extract_global_feature_importance(lr_explainer, top_n=10)

    bundle = {
        "best_model_name": best_model_name,
        "model": best_model,
        "explainer_model": lr_explainer,
        "metrics_comparison": comparison,
        "global_feature_importance": global_importance,
        "features": ALL_FEATURES,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }

    if save_model:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_path)

    return bundle


def load_or_train_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    csv_path: Path = DEFAULT_CSV_PATH,
) -> Dict[str, Any]:
    """Load saved model bundle from disk, or train automatically if not found."""
    if model_path.exists():
        return joblib.load(model_path)
    return train_and_evaluate(csv_path=csv_path, model_path=model_path, save_model=True)


def _format_human_reason(feature_name: str, contribution: float, customer: Dict[str, Any]) -> str:
    """Turn a transformed feature contribution into a plain-English reason for analysts."""
    direction = "increases churn risk" if contribution > 0 else "helps retain customer"

    if feature_name == "tenure":
        months = int(customer["tenure"])
        label = f"Short tenure ({months} months)" if months < 12 else f"Longer tenure ({months} months)"
        return f"{label} {direction}"
    if feature_name == "MonthlyCharges":
        bill = float(customer["MonthlyCharges"])
        return f"Monthly charges (${bill:.2f}) {direction}"
    if feature_name == "TotalCharges":
        total = float(customer["TotalCharges"])
        return f"Total lifetime spend (${total:.2f}) {direction}"

    if "_" in feature_name:
        col, val = feature_name.split("_", 1)
        readable_map = {
            "Contract": f"'{val}' contract",
            "InternetService": f"'{val}' internet service",
            "OnlineSecurity": f"Online Security = '{val}'",
            "TechSupport": f"Tech Support = '{val}'",
            "PaymentMethod": f"Payment via '{val}'",
            "SeniorCitizen": "Senior Citizen status" if val == "Yes" else "Non-Senior status",
            "Partner": "Has partner" if val == "Yes" else "No partner",
            "Dependents": "Has dependents" if val == "Yes" else "No dependents",
            "gender": f"Gender = '{val}'",
        }
        phrase = readable_map.get(col, f"{col} = '{val}'")
        return f"{phrase} {direction}"

    return f"{feature_name} {direction}"


def _prepare_single_row(customer_data: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalize incoming customer payload (e.g. from FastAPI) into a 1-row DataFrame."""
    merged = {**DEFAULT_CUSTOMER_INPUT, **customer_data}

    # Normalize SeniorCitizen to 'Yes'/'No' regardless of whether API sent 0/1 or 'Yes'/'No'
    sc = merged["SeniorCitizen"]
    if sc in (1, "1", True, "Yes", "yes"):
        merged["SeniorCitizen"] = "Yes"
    else:
        merged["SeniorCitizen"] = "No"

    merged["tenure"] = int(merged["tenure"])
    merged["MonthlyCharges"] = float(merged["MonthlyCharges"])
    if "TotalCharges" not in merged or merged["TotalCharges"] is None:
        merged["TotalCharges"] = round(merged["tenure"] * merged["MonthlyCharges"], 2)
    else:
        merged["TotalCharges"] = float(merged["TotalCharges"])

    row_df = pd.DataFrame([{col: merged[col] for col in ALL_FEATURES}])
    return row_df, merged


def predict_customer_churn(
    customer_data: Dict[str, Any],
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Predict churn probability, risk tier (Low/Medium/High), and Top 3 local reasons.
    Local reasons are computed via exact linear log-odds attribution (x_j * coef_j).
    """
    if bundle is None:
        bundle = load_or_train_model()

    row_df, clean_customer = _prepare_single_row(customer_data)

    model: Pipeline = bundle["model"]
    explainer: Pipeline = bundle["explainer_model"]

    prob = float(model.predict_proba(row_df)[0][1])
    if prob >= 0.65:
        risk_level = "High"
    elif prob >= 0.35:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    # Exact additive log-odds contribution per active feature from Logistic Regression
    preprocessor = explainer.named_steps["preprocessor"]
    clf = explainer.named_steps["classifier"]
    x_transformed = preprocessor.transform(row_df)[0]
    feature_names = preprocessor.get_feature_names_out()
    contributions = x_transformed * clf.coef_[0]

    scored_factors = []
    for raw_name, contrib in zip(feature_names, contributions):
        # Ignore inactive One-Hot columns (x_j == 0)
        if abs(float(contrib)) < 1e-6:
            continue
        clean_name = raw_name.replace("num__", "").replace("cat__", "")
        scored_factors.append(
            {
                "feature": clean_name,
                "contribution": round(float(contrib), 4),
                "reason": _format_human_reason(clean_name, float(contrib), clean_customer),
            }
        )

    # Sort by strongest impact matching the predicted risk direction first, then absolute magnitude
    if prob >= 0.5:
        scored_factors.sort(key=lambda item: item["contribution"], reverse=True)
    else:
        scored_factors.sort(key=lambda item: item["contribution"])

    top_factors = scored_factors[:3]

    return {
        "churn_probability": round(prob, 4),
        "churn_percentage": round(prob * 100, 1),
        "risk_level": risk_level,
        "model_used": bundle["best_model_name"],
        "top_reasons": [f["reason"] for f in top_factors],
        "feature_contributions": top_factors,
    }


if __name__ == "__main__":
    print("=" * 68)
    print("STEP 3A: TRAINING & COMPARING CHURN MODELS (BALANCED WEIGHTS)")
    print("=" * 68)
    result = train_and_evaluate()
    print(f"Train rows: {result['train_size']} | Test rows: {result['test_size']}")
    print(f"Selected Best Model (by ROC-AUC): {result['best_model_name']}\n")

    for model_name, m in result["metrics_comparison"].items():
        print(
            f"  {model_name:20s} | Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} "
            f"| Rec: {m['recall']:.4f} | F1: {m['f1_score']:.4f} | ROC-AUC: {m['roc_auc']:.4f}"
        )

    print("\nTop 5 Global Risk Drivers (Logistic Regression Coefficients):")
    for item in result["global_feature_importance"][:5]:
        print(f"  - {item['feature']:35s}: {item['weight']:+.4f} ({item['direction']})")

    sample = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "tenure": 2,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 92.5,
    }
    pred = predict_customer_churn(sample, bundle=result)
    print("\nSample Customer Prediction:")
    print(f"  Probability: {pred['churn_percentage']}% | Risk Level: {pred['risk_level']}")
    print("  Top 3 Reasons:")
    for r in pred["top_reasons"]:
        print(f"    * {r}")
    print("=" * 68)
