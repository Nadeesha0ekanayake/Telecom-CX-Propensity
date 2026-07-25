"""Phase 4 — routing simulation (deck slides 10-12).

Tiers customers by calibrated risk score, routes to domain squads by their
largest SHAP contribution, and measures risk-ranked routing against random
triage under fixed intervention capacity.

Usage: python -m src.routing.simulate
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/processed")
DOMAINS = ["network", "billing", "self_service", "support", "product"]

# deck slide 11 thresholds
TIERS = [
    ("CRITICAL", 8.5, "immediate senior agent"),
    ("HIGH", 8.0, "priority queue < 1 hr"),
    ("MEDIUM", 6.0, "standard queue / proactive outreach"),
    ("LOW", 0.0, "proactive chat education"),
]


def tier_of(score: float) -> str:
    for name, lo, _ in TIERS:
        if score >= lo:
            return name
    return "LOW"


def main():
    df = pd.read_parquet(OUT / "risk_scores.parquet")
    contrib = df[[f"contrib_{d}" for d in DOMAINS]]
    df["squad"] = contrib.idxmax(axis=1).str.removeprefix("contrib_")
    df["tier"] = df["risk_score"].map(tier_of)

    print("=== tier table (2,000 scored customers) ===")
    t = (df.groupby("tier")
           .agg(n=("churn", "size"), churn_rate=("churn", "mean"))
           .reindex([t[0] for t in TIERS]))
    t["churners"] = (t.n * t.churn_rate).round(0).astype(int)
    print(t.round(3).to_string())

    print("\n=== squad assignment (by dominant SHAP domain) ===")
    print(df.groupby("squad").agg(n=("churn", "size"), churn_rate=("churn", "mean"),
                                  mean_score=("risk_score", "mean")).round(2).to_string())

    # capacity experiment: we can intervene on only k% of customers
    print("\n=== capture: risk-ranked vs random triage at fixed capacity ===")
    total_churners = df["churn"].sum()
    ranked = df.sort_values("risk_score", ascending=False)
    print(f"{'capacity':>9}{'ranked capture':>16}{'random capture':>16}{'lift':>6}")
    for k in [0.1, 0.2, 0.3, 0.4]:
        n = int(len(df) * k)
        cap = ranked.head(n)["churn"].sum() / total_churners
        print(f"{k:>9.0%}{cap:>16.1%}{k:>16.0%}{cap/k:>6.1f}x")

    # slide-10 demo: 5 concurrent customers
    print("\n=== '5 concurrent customers' demo (deck slide 10) ===")
    demo = pd.concat([
        df[df.tier == "CRITICAL"].sample(1, random_state=1),
        df[df.tier == "HIGH"].sample(1, random_state=2),
        df[df.tier == "MEDIUM"].sample(2, random_state=3),
        df[df.tier == "LOW"].sample(1, random_state=4),
    ]).sort_values("risk_score", ascending=False)
    for i, (cid, r) in enumerate(demo.iterrows()):
        top_doms = contrib.loc[cid].sort_values(ascending=False).head(2)
        why = " + ".join(f"{d.removeprefix('contrib_')} ({v:+.2f})" for d, v in top_doms.items())
        action = next(a for name, lo, a in TIERS if name == r.tier)
        print(f"Customer {chr(65+i)} (id {cid}): {r.risk_score:.1f}/10 {r.tier:<9}"
              f"-> {r.squad} squad, {action} | why: {why}")

    df[["risk_score", "tier", "squad", "churn"]].to_parquet(OUT / "routing.parquet")
    print(f"\nsaved -> {OUT/'routing.parquet'}")


if __name__ == "__main__":
    main()
