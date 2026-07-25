# Phase 3 — Propensity Models (0–10 Risk Scores)

Reproduces the deck's slides 5/9/11 with a technically correct pipeline:
**LightGBM classifier → Platt calibration (`CalibratedClassifierCV`) →
probability × 10 = risk score.** (The deck described Platt scaling on a
regressor — a muddle; calibration applies to classifiers, and this is the
defensible construction.)

Dataset: 2,000 customers × 49 features (37 structured Cell2Cell + engineered,
12 transcript-derived), churn label real, 40% churn (oversampled from 28.8%).

## Model comparison (held-out 25%, AUC)

| Feature set | n features | AUC | Brier |
|---|---|---|---|
| structured only | 37 | **0.662** | 0.226 |
| LLM-extracted only | 12 | 0.844 | 0.159 |
| combined | 49 | **0.892** | 0.128 |

### Read these numbers correctly

- **Structured-only 0.662 is the honest real-world benchmark** — real
  features, real churn label, and consistent with published Cell2Cell
  results (~0.62–0.68). This is the number a skeptic should anchor on.
- **The LLM-feature uplift (0.662 → 0.892) is a signal-recovery result, not
  a real-world uplift claim.** Transcripts were generated *conditioned on*
  churn (severity, resolution, frustration), so transcript features contain
  injected signal by construction. What the experiment demonstrates:
  the extraction stage recovers that signal almost losslessly through the
  generate → extract → model pipeline — i.e. the plumbing works end to end.
  Real-world uplift requires real transcripts paired with real outcomes.

## Calibration

Risk-score deciles vs actual churn rate (held-out via full-data scoring):

| Score band | Actual churn | n |
|---|---|---|
| 0–2 | 2% | 877 |
| 2–4 | 8% | 317 |
| 4–6 | 52% | 64 |
| 6–8 | 96% | 362 |
| 8–10 | 99% | 380 |

Monotone and sharp (synthetic conditioning makes separation easier than
reality). Caveat: calibrated at 40% sample prevalence — deployment would
recalibrate to the 28.8% population base rate.

## Explainability (SHAP, slide 11's "why 9.2?")

Top drivers (mean |SHAP|): `x_sentiment` (1.49), `x_leave_intent` (1.25),
`CurrentEquipmentDays` (0.44), `PercChangeMinutes` (0.42),
`x_distilbert_neg` (0.39), `x_frustration` (0.38). Transcript features
dominate (expected, per above); equipment age and usage-change lead the
structured block — matching real churn literature.

Per-customer, per-domain SHAP contributions (network/billing/support/
product/self-service) are saved alongside the scores — the input to the
Phase 4 routing simulation (deck slides 7/10).

## Artefacts

- `data/processed/risk_scores.parquet` — CustomerID, churn, risk_score 0–10,
  per-domain SHAP contributions
- `src/models/propensity.py` — full pipeline
