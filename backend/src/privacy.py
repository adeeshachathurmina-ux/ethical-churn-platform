"""
Step 2A: PII Data Masking, Anonymization & Password Security
Modules applied:
  - Ethics in Data Science (PII Anonymization & Masking — PDPA / GDPR principles)
  - Fundamentals of Data Communication and Security (Salted PBKDF2-SHA256 Hashing)
"""

import hashlib
import hmac
import secrets
from typing import Dict, List

DEFAULT_ANON_SALT = "nsbm-ethical-churn-salt-v1"


def anonymize_customer_id(customer_id: str, salt: str = DEFAULT_ANON_SALT) -> str:
    """
    Convert a raw Customer ID (PII) into a one-way SHA-256 hash token.
    - Deterministic: same customerID produces the same hash (allows SQL joins).
    - Irreversible: raw customerID cannot be recovered from the hash.
    """
    payload = f"{salt}:{customer_id.strip()}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:12]
    return f"CUST-{digest}"


def mask_text_identifier(value: str, visible_start: int = 2, visible_end: int = 2) -> str:
    """
    Mask sensitive text (e.g., Customer ID, NIC, Phone) for safe UI display.
    Example: '7590-VHVEG' -> '75******EG', '0771234567' -> '07******67'
    """
    clean = value.strip()
    if len(clean) <= visible_start + visible_end:
        return "*" * len(clean)
    masked_len = len(clean) - visible_start - visible_end
    return f"{clean[:visible_start]}{'*' * masked_len}{clean[-visible_end:]}"


def mask_email(email: str) -> str:
    """
    Mask an email address while preserving the domain for troubleshooting.
    Example: 'adeesha@nsbm.ac.lk' -> 'ad*****@nsbm.ac.lk'
    """
    if "@" not in email:
        return mask_text_identifier(email)
    local_part, domain = email.split("@", 1)
    if len(local_part) <= 2:
        masked_local = "*" * len(local_part)
    else:
        masked_local = local_part[:2] + "*" * (len(local_part) - 2)
    return f"{masked_local}@{domain}"


def hash_password(password: str, iterations: int = 100_000) -> str:
    """
    Hash a password with a unique random 16-byte salt using PBKDF2-HMAC-SHA256.
    Stored format: 'pbkdf2_sha256$<iterations>$<salt_hex>$<hash_hex>'
    """
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    )
    return f"pbkdf2_sha256${iterations}${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """
    Verify a plain-text password against a stored PBKDF2 hash in constant time.
    Uses hmac.compare_digest() to prevent timing attacks.
    """
    try:
        algorithm, iter_str, salt, expected_hex = stored_hash.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
    except ValueError:
        return False

    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    )
    return hmac.compare_digest(dk.hex(), expected_hex)


def get_masking_preview(raw_customer_ids: List[str]) -> List[Dict[str, str]]:
    """
    Build a Before vs After preview table for the Ethics & Privacy dashboard.
    """
    preview: List[Dict[str, str]] = []
    for raw_id in raw_customer_ids:
        preview.append(
            {
                "raw_sample": raw_id,
                "masked_display_id": mask_text_identifier(raw_id),
                "stored_db_hash": anonymize_customer_id(raw_id),
            }
        )
    return preview
