"""Map Cell2Cell customer rows to call scenarios for transcript generation.

Each sampled customer gets a scenario derived from their REAL attributes:
which pain domains the call covers, severity, persona, and resolution outcome.
The churn label conditions tone/persistence — but must NEVER be stated in the
transcript (leakage guard lives in prompts.py).
"""

import hashlib

import numpy as np
import pandas as pd

# Phase 1 prior: long-form complaint mix (reports/phase1_taxonomy.md)
DOMAIN_PRIOR = {
    "billing": 0.40,
    "support": 0.23,
    "network": 0.16,
    "product": 0.15,
    "self_service": 0.06,
}

PERSONAS = ["calm", "frustrated", "confused", "assertive", "chatty", "terse"]


def _num(row: pd.Series, col: str) -> float:
    """NaN-safe numeric fetch (`NaN or 0` is a trap — NaN is truthy)."""
    v = row.get(col)
    return 0.0 if v is None or pd.isna(v) else float(v)


def _rng(customer_id: int) -> np.random.Generator:
    """Deterministic per-customer RNG so generation is reproducible."""
    seed = int(hashlib.sha256(str(customer_id).encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed)


def domain_weights(row: pd.Series) -> dict:
    """Blend the Phase 1 prior with the customer's own signal strength."""
    signal = {
        "network": _num(row, "DroppedBlockedCalls") / 10
        + _num(row, "UnansweredCalls") / 40,
        "billing": max(_num(row, "OverageMinutes"), 0) / 40
        + max(_num(row, "PercChangeRevenues"), 0) / 20,
        "support": _num(row, "CustomerCareCalls") / 2
        + _num(row, "RetentionCalls") * 2,
        "product": (_num(row, "CurrentEquipmentDays") > 600) * 1.0
        + (row.get("HandsetRefurbished") == "Yes") * 0.5,
        "self_service": 0.1,  # no direct signal in Cell2Cell — prior only
    }
    w = {d: DOMAIN_PRIOR[d] * (1 + signal[d]) for d in DOMAIN_PRIOR}
    total = sum(w.values())
    return {d: v / total for d, v in w.items()}


def build_scenario(row: pd.Series) -> dict:
    """Derive the full generation scenario + ground-truth labels for one customer."""
    rng = _rng(int(row["CustomerID"]))
    churned = row["Churn"] == "Yes"

    weights = domain_weights(row)
    domains = list(weights)
    probs = np.array([weights[d] for d in domains])

    # ~55% of serious calls span 2 domains (Phase 1: 87% of narratives are 2+)
    n_domains = 2 if rng.random() < 0.55 else 1
    picked = list(rng.choice(domains, size=n_domains, replace=False, p=probs))

    # severity 1-10: churners skew high; long-tenure + high-value adds stakes
    base = rng.normal(6.5 if churned else 4.5, 1.6)
    severity = int(np.clip(round(base + 0.8 * (n_domains - 1)), 1, 10))

    # resolution correlated with churn (unresolved pain drives leaving)
    unresolved = rng.random() < (0.65 if churned else 0.25)
    repeat_contact = _num(row, "CustomerCareCalls") >= 1 or rng.random() < (
        0.5 if churned else 0.2
    )

    frustration = (
        "escalating" if churned and severity >= 6
        else "high" if severity >= 7
        else "moderate" if severity >= 4
        else "low"
    )

    return {
        "customer_id": int(row["CustomerID"]),
        "churn": bool(churned),
        "domains": picked,
        "severity": severity,
        "unresolved": bool(unresolved),
        "repeat_contact": bool(repeat_contact),
        "frustration_trend": frustration,
        "persona": str(rng.choice(PERSONAS)),
        # conditioning facts drawn from the real row (safe to voice in-call)
        "facts": {
            "months_in_service": int(_num(row, "MonthsInService")),
            "monthly_revenue": _num(row, "MonthlyRevenue"),
            "overage_minutes": _num(row, "OverageMinutes"),
            "dropped_blocked_calls": _num(row, "DroppedBlockedCalls"),
            "customer_care_calls": _num(row, "CustomerCareCalls"),
            "equipment_days": int(_num(row, "CurrentEquipmentDays")),
            "occupation": str(row.get("Occupation") or "Other"),
            "credit_rating": str(row.get("CreditRating") or ""),
        },
    }


def sample_customers(
    df: pd.DataFrame, n: int, seed: int = 42, churn_balance: float = 0.4
) -> pd.DataFrame:
    """Sample n customers, oversampling churners to churn_balance."""
    churned = df[df["Churn"] == "Yes"]
    stayed = df[df["Churn"] == "No"]
    n_churn = int(n * churn_balance)
    picked = pd.concat(
        [
            churned.sample(min(n_churn, len(churned)), random_state=seed),
            stayed.sample(n - min(n_churn, len(churned)), random_state=seed),
        ]
    )
    return picked.sample(frac=1, random_state=seed).reset_index(drop=True)
