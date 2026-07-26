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

## Before you start — prerequisites & known bottlenecks

Read this first; every item below WILL stop you mid-path if unsorted.

| # | You need | For | Notes |
|---|---|---|---|
| 1 | Python ≥ 3.11 + the pinned `requirements.txt` | everything | `uv` recommended but plain `pip install -r requirements.txt` works |
| 2 | **A free Kaggle account + manual browser downloads** | Phases 1, 2a, 3 | Kaggle has no anonymous downloads. **`src.models.propensity` needs the raw Cell2Cell CSV — the committed data is NOT enough for it.** Links in `docs/dataset-research.md`; links can rot — dataset names are in the doc if they move |
| 3 | **An Anthropic API key with prepaid credit (~$20 to fully rebuild)** | Phases 2a/2b regeneration only | There is no free API tier. **You can skip these phases entirely** — all 2,000 transcripts, labels and extractions are committed (Path A below) |
| 4 | A ~255 MB HuggingFace model download | DistilBERT baseline only | HF blocks anonymous CDN downloads (403) — use a browser or a free HF token; see the DistilBERT section |
| 5 | Patience with corporate networks | any download | SSL-inspecting proxies break Python TLS — `truststore` (pinned in requirements) fixes it |

Other caveats: LLM outputs are not bit-reproducible (re-running Phase 2a/2b
gives different transcripts/extractions even with the same key); the model
IDs (`claude-sonnet-5`, `claude-haiku-4-5`) and the `PRICES` dicts in
`src/generation/generate.py` / `src/extraction/extract.py` reflect mid-2026
and will drift; committed `batch_id.txt` files are artefacts of the original
run and useless to you.

## Run it

### Path A — no API key, no cost (recommended first)

Uses the committed synthetic corpus and extractions. Only needs the
Cell2Cell download from Kaggle (prerequisite 2) placed in `data/raw/cell2cell/`.

```sh
uv venv && uv pip install -r requirements.txt
python -m src.models.propensity     # trains + calibrates from committed features
python -m src.routing.simulate      # tiering, squads, capacity experiment
```

Optional extras for Path A: the taxonomy step additionally needs the Comcast
and Twitter Kaggle downloads, then run in this order:

```sh
python -m src.prep_twitter          # reconstructs 75k support threads (required BEFORE taxonomy)
python -m src.taxonomy
```

### Path B — full rebuild (API key + ~$20 of credit)

All generation/extraction commands are **dry-run by default** and print a
cost estimate before you spend anything. Put your key in `.env`
(copy `.env.example`).

```sh
python -m src.generation.generate --n 20            # dry-run: prompts + cost table, no API calls
python -m src.generation.generate --n 20 --pilot    # small direct run (~$0.30)
python -m src.generation.generate --n 2000 --live --model claude-sonnet-5   # Batch API
python -m src.extraction.extract                    # dry-run cost estimate
python -m src.extraction.extract --n 50 --pilot     # extract + score vs ground truth
python -m src.extraction.extract --live --model claude-haiku-4-5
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

(Note: HuggingFace blocks anonymous CDN downloads, and corporate networks
with SSL inspection may need `truststore` — both bitten during this build.)

## Licence

MIT (code AND the synthetic corpus/model outputs in `data/`) — see `LICENSE`.
Raw third-party datasets are not included and keep their own licences.

Total API spend for the original full build: **~$17** (generation $14.09,
extraction ~$2, pilots ~$0.50).
