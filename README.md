# Telecom CX Propensity

End-to-end build of the ML system from my TPG interview presentation
(`docs/reference-deck.pptx`): **contact-centre signals → LLM feature
extraction → calibrated propensity scoring (0–10) → intelligent routing.**

Personal upskilling project. No public dataset pairs call transcripts with
churn outcomes, so the core design is a **synthetic bridge**: call
transcripts are LLM-generated *conditioned on real customers* from the
Cell2Cell churn dataset, giving linked text + structured features + real
churn labels, with exact ground truth at every pipeline stage.

## Pipeline & results

| Phase | What | Headline result |
|---|---|---|
| 1. Taxonomy | 5.6k real complaint narratives + 75k support threads → 5 pain domains | Churn intent concentrates in **billing (10.7%) & support (9.9%)** — ~3× network (3.6%); 87% of serious complaints span 2+ domains |
| 2a. Generation | 2,000 transcripts (Sonnet 5, Batch API, $14) conditioned on real Cell2Cell customers | 0 label leakage, 1.1% brief violations, median 27 turns |
| 2b. Extraction | Haiku + structured outputs → 8 signals/call ($2) | 86–95% accuracy vs ground truth; **the extractor caught errors in the rule-based labels** |
| 2b. Baseline | DistilBERT SST-2, local, $0 | severity corr 0.35 vs LLM's 0.55 — off-the-shelf is NOT the "85–90% sufficient" the deck claimed |
| 3. Propensity | LGBM → Platt calibration → 0–10 score + SHAP | Structured-only AUC **0.662** (matches published Cell2Cell); combined 0.892 (signal recovery, see caveats) |
| 4. Routing | Tiering + squad assignment by dominant SHAP domain | Risk-ranked triage captures **2.5× more churners** than random at any capacity; 94.6% capture at 40% capacity |

Full reports in `reports/`; phase-by-phase detail with honest caveats.

## Honest caveats (read before citing numbers)

- The combined-model AUC (0.892) measures **signal recovery** through the
  generate→extract→model pipeline, not real-world uplift — transcripts were
  generated conditioned on churn. The structured-only 0.662 is the honest
  real-data benchmark.
- Calibration is at 40% sample prevalence (population: 28.8%).
- Synthetic transcripts are cleaner than real calls (no ASR noise).

## Repo map

```
src/prep_twitter.py       thread reconstruction (75k telecom support threads)
src/taxonomy.py           5-domain lexicon classifier + NMF validation
src/generation/           scenario builder + transcript generator (dry-run default)
src/extraction/           LLM extractor (strict JSON schema) + DistilBERT baseline
src/models/propensity.py  LGBM -> calibration -> 0-10 score + SHAP domains
src/routing/simulate.py   tiering, squad routing, capacity experiment
reports/                  per-phase write-ups
docs/                     dataset research + the original interview deck
```

## Run it

```sh
uv venv && uv pip install -r requirements.txt
# data: see docs/dataset-research.md (Kaggle datasets need a browser download)
python -m src.taxonomy
python -m src.generation.generate --n 20            # dry-run (no API key needed)
python -m src.generation.generate --n 20 --pilot    # needs ANTHROPIC_API_KEY in .env
python -m src.extraction.extract                    # dry-run cost estimate
python -m src.extraction.extract --n 50 --pilot     # extract + score vs ground truth
python -m src.models.propensity
python -m src.routing.simulate
```

### How the LLM sentiment/signal extraction works

Each transcript goes to Claude (Haiku) with a **structured-outputs JSON
schema** (`src/extraction/schema.py`) — the API guarantees the response
validates against it, so there is no output parsing or retry logic. One call
returns all eight signals:

| Signal | Type |
|---|---|
| `sentiment_score` | 0 (calm) – 10 (furious) |
| `primary_issue_domain` / `secondary_issue_domain` | enum of the 5 pain domains |
| `frustration_trend` | low / moderate / high / escalating |
| `repeat_contact`, `unresolved`, `leave_intent` | booleans |
| `agent_responsiveness` | 0–10 |

The system prompt instructs the model to judge **only from what is said in
the transcript**. Extraction accuracy is measured against the generation
ground truth (86–95% per label — see `reports/phase2b_extraction.md`).
Committed outputs for all 2,000 calls: `data/processed/extracted_features.jsonl`.

### DistilBERT baseline — model download required

`src/extraction/distilbert_baseline.py` expects the pre-trained SST-2
DistilBERT in `models/distilbert-sst2/` (not committed — 255 MB, third-party
weights). Get it from HuggingFace:
https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english

```sh
mkdir -p models/distilbert-sst2
# either: download these four files in a browser into that folder
#   model.safetensors, config.json, tokenizer_config.json, vocab.txt
# or, with an HF account/token:
uv pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download('distilbert-base-uncased-finetuned-sst-2-english',
                  local_dir='models/distilbert-sst2',
                  allow_patterns=['model.safetensors','config.json','tokenizer_config.json','vocab.txt'])"
```

Also uncomment `torch` / `transformers` in `requirements.txt` for this step.
(Note: HuggingFace blocks anonymous CDN downloads, and corporate networks
with SSL inspection may need `truststore` — both bitten during this build.)

Total API spend for the full build: **~$17** (generation $14.09, extraction
~$2, pilots ~$0.50).
