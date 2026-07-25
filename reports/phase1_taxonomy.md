# Phase 1 — Pain-Point Taxonomy on Real Telecom Text

**Inputs:** 5,628 Comcast ConsumerAffairs narratives (long-form) + 75,299 reconstructed
Twitter support threads (short-form; T-Mobile, Comcast, Spectrum, Sprint, Verizon).
**Method:** stemmed keyword-lexicon classifier into the deck's 5 domains
(`src/taxonomy.py`), validated with NMF topic modelling (12 topics, TF-IDF 1-2grams).

## Domain distribution

| Domain | Comcast narratives | Twitter threads |
|---|---|---|
| billing | **42.8%** | 14.9% |
| support | 23.2% | 8.6% |
| network | 15.6% | **26.2%** |
| product | 14.9% | 12.8% |
| self_service | 1.3% | 5.1% |
| unclassified | 2.1% | 32.4% |

Long-form complaints skew billing/support (people write essays about money and being
mistreated); short-form skews network (people tweet the moment the internet drops).
Twitter's 32% unclassified is mostly genuinely vague chatter — NMF found the same
~18% "generic" topic, so this is a property of the medium, not a lexicon failure.

## Key findings

1. **Churn intent concentrates in billing & support, not network.**
   Churn-intent rate by primary domain (both sources): billing 10.7%, support 9.9%,
   product 6.4%, network 3.6%, self_service 3.4%. People threaten to leave over money
   and how they're treated — network pain generates noise but ~3x less leave-intent.
   This is the single most important prior for the propensity models.
2. **Pain compounds across domains.** 87.3% of long-form complaints span 2+ domains
   (median narrative touches billing *and* support *and* product). Directly validates
   the deck's compounding-risk thesis (slide 6): multi-domain complaints are the norm
   in serious complaints, not the exception.
3. **Overall churn-intent base rates:** 23.8% in escalated long-form complaints vs
   4.6% in everyday support tweets — escalation channel itself is a strong signal.
4. **NMF validation:** all substantive unsupervised topics map onto the 5 domains
   (outage/wifi/speed→network, worst-customer-service→support, phone/upgrade→product,
   plan/switch→billing, app→self_service). No missing sixth domain.

## Implications for Phase 2a (synthetic transcript generation)

- **Scenario mix** should follow the *narrative* distribution (calls resemble
  long-form complaints more than tweets): ~40% billing, ~23% support-experience,
  ~16% network, ~15% product, ~5% self-service.
- **Multi-domain calls are mandatory** in the generation design (~50%+ of high-severity
  scenarios should span 2 domains, mirroring the 87% compounding observation).
- Churn-intent language should appear disproportionately in billing/support scenarios.

## Artefacts

- `data/processed/comcast_labelled.parquet`, `twitter_labelled.parquet` — per-text
  domain hits, primary domain, churn-intent flag
- `data/processed/twitter_telecom_threads.parquet` — reconstructed threads
- `src/taxonomy.py` (lexicon + classifier), `src/prep_twitter.py` (thread builder)
