# Telecom CX Propensity — Project Plan

Personal upskilling project. Builds the ML system outlined in the (winning) TPG interview
presentation (`docs/reference-deck.pptx`): contact-centre signals → LLM feature extraction →
propensity risk scoring (0–10) → intelligent routing.

**Not related to hipages.** Personal git identity, no work data, no work conventions.

## Decisions (locked 2026-07-24)

| Decision | Choice | Rationale |
|---|---|---|
| Structured backbone | **Cell2Cell** (71,047 × 58, Kaggle) | Real churn labels, richer than IBM Telco, new territory = upskilling |
| LLM | **Claude API** (direct Anthropic) | Simplest; same model family as the deck's Bedrock story |
| In-house alternative | **DistilBERT sentiment included** | Reproduces the deck's slide-20 cost/accuracy trade-off |
| Transcripts | **Synthetic bridge** | No public dataset pairs transcripts with churn outcomes (verified — see `docs/dataset-research.md`); generate transcripts conditioned on real Cell2Cell customer attributes + outcome |

## Data strategy (layered)

1. **Structured backbone** — Cell2Cell: real churn labels, usage/billing features.
2. **Synthetic bridge** — Claude-generated call transcripts per sampled customer, conditioned on
   their real attributes (plan, tenure, bill changes, churn outcome). Ground-truth extraction
   labels stored alongside. Style-referenced on the talkmap corpus. Guard against label leakage
   (transcript must never state the outcome).
3. **Real-text validation** — extraction prompts validated on real telecom text: Comcast
   complaint narratives + Customer Support on Twitter (Sprint/T-Mobile/Spectrum/Verizon/Comcast
   handles), so extraction quality isn't synthetic-on-synthetic.

Datasets, licences and URLs: `docs/dataset-research.md`.

## Phases

- **Phase 0 — Data acquisition & setup**: kaggle CLI + token, download Cell2Cell, Comcast,
  Twitter subset; sample talkmap from HuggingFace; EDA sanity checks.
- **Phase 1 — Pain-point taxonomy**: cluster/classify real complaint text into the 5 deck
  domains (network, billing, self-service, support, product).
- **Phase 2a — Synthetic transcript generation**: Claude API, conditioned generation,
  leakage-guarded, ground truth persisted.
- **Phase 2b — LLM feature extraction + DistilBERT comparison**: structured JSON per transcript
  (issue type, sentiment 0–10, frustration trend, repeat contact, unresolved); validate vs
  ground truth; DistilBERT sentiment as cost-effective alternative; compare accuracy + cost.
- **Phase 3 — Propensity models**: churn-proxy target, 30+ features, gradient boosting
  classifier → calibrated probability → 0–10 score (fixes the deck's Platt-scaling-on-regression
  muddle), SHAP, per-domain scores.
- **Phase 4 — Routing simulation + write-up**: threshold tiers, capacity-aware queue sim,
  "5 concurrent customers" demo, results notebook + README.

## Stack

Python (local-first), `anthropic`, `transformers`, `lightgbm`/`xgboost`, `scikit-learn`, `shap`,
`pandas`. Notebooks for analysis, `src/` for reusable pipeline code.

## Repo layout

```
data/raw/          # downloaded datasets (gitignored)
data/processed/    # cleaned/joined (gitignored)
data/synthetic/    # generated transcripts + ground truth (gitignored)
src/generation/    # synthetic transcript generation
src/extraction/    # LLM + DistilBERT feature extraction
src/models/        # propensity models, calibration, SHAP
src/routing/       # routing/queue simulation
notebooks/         # EDA, taxonomy, results
docs/              # plan, dataset research, reference deck
reports/           # final write-ups
```
