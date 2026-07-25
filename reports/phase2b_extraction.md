# Phase 2b — LLM Feature Extraction + DistilBERT Comparison

Reproduces the deck's slide-8 (Bedrock extraction) and slide-20 (in-house
alternative) stages with measured numbers.

## LLM extraction (Claude Haiku 4.5, structured outputs, Batch API)

All 2,000 synthetic transcripts → strict-schema JSON (primary/secondary issue
domain, sentiment 0–10, frustration trend, repeat contact, unresolved, leave
intent, agent responsiveness). 2,000/2,000 succeeded, 0 schema failures
(structured outputs guarantee validity). Cost: ~$2 (batch).

### Accuracy vs generation ground truth (n=1,977; brief-violations excluded)

| Label | Accuracy |
|---|---|
| Primary domain ∈ GT domains | 86.5% |
| Unresolved | 95.2% |
| Leave intent | 94.5% |
| Repeat contact | 93.4% |
| Frustration trend (exact / within-1) | 49.6% / ~92% |
| corr(GT severity, extracted sentiment) | 0.55 |

Frustration-exact is depressed by ordinal boundary fuzziness (GT is a
generation *instruction*; the realised transcript legitimately drifts a
class). Within-one-class agreement ~92%.

### The extractor audited the labels

The pilot showed 9 leave-intent "false positives" — all were extractor
CORRECT: the GT regex matched "switching to" but not "switching carriers".
After correcting the label regex, pilot leave-intent accuracy = 100%.
Lesson for the write-up: LLM extraction is strong enough to audit
rule-based labelling.

## DistilBERT baseline (slide 20's in-house alternative)

Pre-trained SST-2 DistilBERT (67M params, local, $0), customer-side text.

| Aggregation | corr with GT severity |
|---|---|
| Whole-call blob (512-tok truncation) | 0.22 |
| Per-utterance mean | 0.35 |
| Last-third mean (escalation-aware) | 0.30 |
| **LLM sentiment (reference)** | **0.55** |

DistilBERT and LLM sentiment correlate 0.59 — measuring the same construct,
but DistilBERT is much noisier on support-call language (SST-2 is movie
reviews; problem-description text reads "negative" regardless of severity).

## Slide-20 trade-off table, now with evidence

| | Claude (Haiku, batch) | DistilBERT (local) |
|---|---|---|
| Signals extracted | 8 (domains, sentiment, flags…) | sentiment only |
| Severity correlation | 0.55 | 0.35 |
| Label accuracy | 86–95% | n/a |
| Cost per 2,000 calls | ~$2 | $0 |
| Speed | ~30 min (batch) | 72 s local |
| Data leaves premises | yes | no |
| Setup | prompt + schema | model download; would need domain fine-tune to compete |

Deck claim check: slide 20 said "sentiment accuracy 85–90% (sufficient for
scoring)" for the in-house option — **not supported** for an off-the-shelf
SST-2 model on this domain; a domain fine-tune (we now have 2,000 labelled
calls to do it with) would be required. The "single API call extracts all
signals" claim for the LLM route is supported.

## Artefacts

- `data/processed/extracted_features.jsonl` — 2,000 LLM extractions
- `data/processed/distilbert_sentiment.jsonl` — per-call DistilBERT scores
- `src/extraction/` — schema, extractor CLI, DistilBERT baseline
- `models/distilbert-sst2/` — local weights (gitignored)
