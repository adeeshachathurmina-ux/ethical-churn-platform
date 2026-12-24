"""
Automated Unit Tests for Step 2 (Privacy Masking + SQLite Database)
Run locally with: pytest -v
Runs automatically in GitHub Actions CI on every Pull Request!
"""

from pathlib import Path

from src.database import (
    DEFAULT_CSV_PATH,
    authenticate_user,
    get_overview_stats,
    get_recent_predictions,
    init_db,
    load_csv_to_db,
    log_prediction,
)
from src.privacy import (
    anonymize_customer_id,
    get_masking_preview,
    hash_password,
    mask_email,
    mask_text_identifier,
    verify_password,
)


def test_anonymize_customer_id_is_deterministic_and_hides_raw_id() -> None:
    raw_id = "7590-VHVEG"
    hashed_1 = anonymize_customer_id(raw_id)
    hashed_2 = anonymize_customer_id(raw_id)

    assert hashed_1 == hashed_2
    assert hashed_1.startswith("CUST-")
    assert raw_id not in hashed_1


def test_mask_text_and_email() -> None:
    assert mask_text_identifier("7590-VHVEG") == "75******EG"
    assert mask_text_identifier("0771234567") == "07******67"
    assert mask_email("adeesha@nsbm.ac.lk") == "ad*****@nsbm.ac.lk"


def test_password_hashing_uses_unique_salt_and_verifies() -> None:
    hash_1 = hash_password("nsbm2026")
    hash_2 = hash_password("nsbm2026")

    # Two hashes of the exact same password must differ due to random salt
    assert hash_1 != hash_2
    assert verify_password("nsbm2026", hash_1) is True
    assert verify_password("wrong_password", hash_1) is False


def test_masking_preview_structure() -> None:
    preview = get_masking_preview(["7590-VHVEG", "5575-GNVDE"])
    assert len(preview) == 2
    assert preview[0]["masked_display_id"] == "75******EG"
    assert preview[0]["stored_db_hash"].startswith("CUST-")


def test_sqlite_init_load_and_sql_aggregations(tmp_path: Path) -> None:
    test_db = tmp_path / "test_churn.db"
    init_db(test_db)

    # Verify demo login works & wrong password fails
    user = authenticate_user("analyst", "nsbm2026", db_path=test_db)
    assert user == {"username": "analyst", "role": "analyst"}
    assert authenticate_user("analyst", "badpass", db_path=test_db) is None

    # Load full IBM Telco dataset into temporary test DB
    loaded_count = load_csv_to_db(csv_path=DEFAULT_CSV_PATH, db_path=test_db)
    assert loaded_count == 7043

    stats = get_overview_stats(db_path=test_db)
    assert stats["total_customers"] == 7043
    assert stats["churned_customers"] == 1869
    assert stats["retained_customers"] == 5174
    assert stats["churn_rate_pct"] == 26.54
    assert len(stats["churn_by_contract"]) == 3

    # Verify raw customer IDs are masked in stored rows
    first_sample = stats["masked_sample_rows"][0]
    assert first_sample["customer_hash"].startswith("CUST-")
    assert "*" in first_sample["masked_customer_id"]


def test_prediction_logging_roundtrip(tmp_path: Path) -> None:
    test_db = tmp_path / "test_logs.db"
    init_db(test_db)

    log_id = log_prediction(
        predicted_by="analyst",
        gender="Female",
        senior_citizen=1,
        tenure=3,
        contract="Month-to-month",
        monthly_charges=89.5,
        churn_probability=0.78,
        risk_level="High",
        top_reasons=["Month-to-month contract", "Short tenure (3 months)"],
        db_path=test_db,
    )
    assert log_id == 1

    logs = get_recent_predictions(limit=5, db_path=test_db)
    assert len(logs) == 1
    assert logs[0]["risk_level"] == "High"
    assert logs[0]["top_reasons"] == [
        "Month-to-month contract",
        "Short tenure (3 months)",
    ]
