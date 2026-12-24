"""
Step 2B: SQLite Relational Database & Privacy-Safe Data Loader
Modules applied:
  - Database Management Systems (Normalized Tables, PK/FK, CHECK constraints, Indexes, SQL Queries)
  - Ethics in Data Science (Only anonymized/masked customer IDs stored in DB)
  - Fundamentals of Data Communication and Security (Parameterized queries prevent SQL Injection)
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.privacy import (
    anonymize_customer_id,
    hash_password,
    mask_text_identifier,
    verify_password,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "churn_platform.db"
DEFAULT_CSV_PATH = BASE_DIR / "data" / "telco_churn.csv"


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with Foreign Keys enabled and dict-like row access."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the 3 relational tables, indexes, and a default demo analyst user."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'analyst' CHECK (role IN ('admin', 'analyst')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS customers (
                customer_hash TEXT PRIMARY KEY,
                masked_customer_id TEXT NOT NULL,
                gender TEXT NOT NULL,
                senior_citizen INTEGER NOT NULL CHECK (senior_citizen IN (0, 1)),
                partner TEXT NOT NULL,
                dependents TEXT NOT NULL,
                tenure INTEGER NOT NULL,
                contract TEXT NOT NULL,
                internet_service TEXT NOT NULL,
                payment_method TEXT NOT NULL,
                monthly_charges REAL NOT NULL,
                total_charges REAL NOT NULL,
                churn TEXT NOT NULL CHECK (churn IN ('Yes', 'No'))
            );

            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                predicted_by TEXT NOT NULL,
                gender TEXT NOT NULL,
                senior_citizen INTEGER NOT NULL CHECK (senior_citizen IN (0, 1)),
                tenure INTEGER NOT NULL,
                contract TEXT NOT NULL,
                monthly_charges REAL NOT NULL,
                churn_probability REAL NOT NULL,
                risk_level TEXT NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High')),
                top_reasons TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (predicted_by) REFERENCES users(username)
            );

            CREATE INDEX IF NOT EXISTS idx_customers_contract ON customers(contract);
            CREATE INDEX IF NOT EXISTS idx_customers_churn ON customers(churn);
            CREATE INDEX IF NOT EXISTS idx_predictions_created ON prediction_logs(created_at);
            """
        )

        # Seed default demo users only if they don't already exist
        demo_users = [
            ("analyst", "nsbm2026", "analyst"),
            ("admin", "admin2026", "admin"),
        ]
        for username, plain_pw, role in demo_users:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ?", (username,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                    (username, hash_password(plain_pw), role),
                )


def load_csv_to_db(
    csv_path: Path = DEFAULT_CSV_PATH, db_path: Path = DEFAULT_DB_PATH
) -> int:
    """
    Clean raw CSV data, apply PII anonymization/masking, and load into SQLite.
    Returns total rows inserted/updated.
    """
    df = pd.read_csv(csv_path)

    # Clean the 11 blank TotalCharges values found in Step 1 EDA
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    records = [
        (
            anonymize_customer_id(str(row["customerID"])),
            mask_text_identifier(str(row["customerID"])),
            str(row["gender"]),
            int(row["SeniorCitizen"]),
            str(row["Partner"]),
            str(row["Dependents"]),
            int(row["tenure"]),
            str(row["Contract"]),
            str(row["InternetService"]),
            str(row["PaymentMethod"]),
            float(row["MonthlyCharges"]),
            float(row["TotalCharges"]),
            str(row["Churn"]),
        )
        for _, row in df.iterrows()
    ]

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO customers (
                customer_hash, masked_customer_id, gender, senior_citizen,
                partner, dependents, tenure, contract, internet_service,
                payment_method, monthly_charges, total_charges, churn
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )

    return len(records)


def authenticate_user(
    username: str, password: str, db_path: Path = DEFAULT_DB_PATH
) -> Optional[Dict[str, str]]:
    """Verify login credentials against SQLite using salted PBKDF2 hashing."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT username, password_hash, role FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    if row is None:
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    return {"username": row["username"], "role": row["role"]}


def get_overview_stats(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Run SQL aggregations to power the Overview Dashboard KPIs & charts."""
    with get_connection(db_path) as conn:
        summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_customers,
                SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
                SUM(CASE WHEN churn = 'No' THEN 1 ELSE 0 END) AS retained_customers,
                ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
                ROUND(AVG(tenure), 1) AS avg_tenure_months
            FROM customers
            """
        ).fetchone()

        contract_rows = conn.execute(
            """
            SELECT
                contract,
                COUNT(*) AS total,
                SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
                ROUND(100.0 * SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate
            FROM customers
            GROUP BY contract
            ORDER BY churn_rate DESC
            """
        ).fetchall()

        sample_customers = conn.execute(
            """
            SELECT customer_hash, masked_customer_id, gender, senior_citizen,
                   tenure, contract, monthly_charges, churn
            FROM customers
            LIMIT 5
            """
        ).fetchall()

    total = summary["total_customers"] or 0
    churned = summary["churned_customers"] or 0
    churn_rate = round((churned / total) * 100, 2) if total > 0 else 0.0

    return {
        "total_customers": total,
        "churned_customers": churned,
        "retained_customers": summary["retained_customers"] or 0,
        "churn_rate_pct": churn_rate,
        "avg_monthly_charges": summary["avg_monthly_charges"] or 0.0,
        "avg_tenure_months": summary["avg_tenure_months"] or 0.0,
        "churn_by_contract": [dict(r) for r in contract_rows],
        "masked_sample_rows": [dict(r) for r in sample_customers],
    }


def log_prediction(
    predicted_by: str,
    gender: str,
    senior_citizen: int,
    tenure: int,
    contract: str,
    monthly_charges: float,
    churn_probability: float,
    risk_level: str,
    top_reasons: List[str],
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Save a churn prediction audit log entry to SQLite and return its ID."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_logs (
                predicted_by, gender, senior_citizen, tenure, contract,
                monthly_charges, churn_probability, risk_level, top_reasons
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                predicted_by,
                gender,
                senior_citizen,
                tenure,
                contract,
                monthly_charges,
                churn_probability,
                risk_level,
                json.dumps(top_reasons),
            ),
        )
        return int(cursor.lastrowid)


def get_recent_predictions(
    limit: int = 10, db_path: Path = DEFAULT_DB_PATH
) -> List[Dict[str, Any]]:
    """Fetch the most recent prediction logs from SQLite."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, predicted_by, gender, senior_citizen, tenure, contract,
                   monthly_charges, churn_probability, risk_level, top_reasons, created_at
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        item["top_reasons"] = json.loads(item["top_reasons"])
        results.append(item)
    return results


if __name__ == "__main__":
    print("=" * 65)
    print("STEP 2: INITIALIZING SQLITE DATABASE & LOADING MASKED DATA")
    print("=" * 65)
    init_db()
    inserted = load_csv_to_db()
    stats = get_overview_stats()
    print(f"Database file     : {DEFAULT_DB_PATH}")
    print(f"Rows loaded       : {inserted}")
    print(f"Churned / Retained: {stats['churned_customers']} / {stats['retained_customers']} ({stats['churn_rate_pct']}%)")
    print(f"Avg Monthly Bill  : ${stats['avg_monthly_charges']}")
    print("\nChurn by Contract (SQL GROUP BY):")
    for row in stats["churn_by_contract"]:
        print(f"  - {row['contract']:16s}: {row['churn_rate']:5.2f}% ({row['churned']}/{row['total']})")
    print("\nSample Masked Rows Stored in DB (No Raw Customer IDs!):")
    for row in stats["masked_sample_rows"][:3]:
        print(f"  - {row['customer_hash']} | Display: {row['masked_customer_id']} | {row['contract']} | Churn: {row['churn']}")
    print("=" * 65)
