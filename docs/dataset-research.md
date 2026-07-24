# Public Datasets for Telecom Contact-Centre CX Analytics (Pain-Point Detection + Churn/Risk Propensity)

**Date:** 2026-07-24
**Purpose:** Personal ML project simulating a telecom contact-centre pipeline: transcripts → LLM feature extraction (30+ features) → risk/propensity scoring (0–10) → routing simulation.
**Method:** Every dataset below was verified live on 2026-07-24 by fetching the actual hosting page (HuggingFace, Kaggle, UCI, kdd.org, Harvard Dataverse, GitHub, FCC open data) — not from memory. Kaggle pages are JS-rendered, so existence was confirmed via page titles plus corroborating sources; download-level verification noted where done.

---

## Summary

All four required categories have at least one viable, currently-available dataset. The standout single find is **talkmap/telecom-conversation-corpus** on HuggingFace — ~200,000 synthetic telecom customer-service conversations (3.7M utterance rows), MIT-licensed, exactly the target domain. The hardest gap, as expected, is **ground-truth risk/churn labels attached to transcripts** — no public dataset pairs real call transcripts with churn outcomes. The FCC complaints database (3.58M rows) turns out to carry **no narrative text** (categories only), making the Kaggle Comcast/ConsumerAffairs complaint narratives the best real complaint text. Structured churn data is plentiful and healthy (Cell2Cell 71k, KDD Cup 2009 Orange — download link verified returning HTTP 200 today, Iranian churn on UCI). The recommended approach is a **synthetic-bridge design**: seed LLM-generated transcripts from real structured churn records so the churn label transfers to the transcript as controlled ground truth, then validate the extraction layer against real text (Twitter telecom support threads, Comcast narratives).

---

## Key Findings

1. **talkmap/telecom-conversation-corpus (HF, MIT)** — 3,726,699 utterance rows ≈ 200k conversations, synthetic telecom support dialogues (dropped calls, reception, data issues). Verified live. Best-in-class transcript source for this exact domain; unlabeled, so labels must be generated.
2. **No public dataset links transcripts to churn outcomes.** Ground truth for "risk" must be manufactured (synthetic conditioning) or proxied (complaint escalation, unresolved status, expressed cancellation intent).
3. **FCC consumer complaints DB has no narrative text.** Verified via the Socrata metadata API: 3,586,045 rows, structured fields only (Form, Method, Issue category, location, dates). Useful for issue-taxonomy priors and volume calibration, not for NLP input.
4. **The Kaggle Comcast dataset is two files**: `comcast_fcc_complaints_2015.csv` (2,224 rows, verified header: short "Customer Complaint" title + channel/status/geo fields) and `comcast_consumeraffairs_complaints.csv` (scraped ConsumerAffairs reviews with full free-text narratives, no labels). The latter is the only real, telecom-specific long-form complaint text found.
5. **Customer Support on Twitter (Kaggle, CC BY-NC-SA 4.0)** is live, ~3M tweets, and includes at least four US telecom/cable support handles with substantial volume: sprintcare (~25.8k), TMobileHelp (~36.6k), Ask_Spectrum (~32.2k), VerizonSupport, plus comcastcares. TweetSumm (1,100 expert-summarized dialogs, CDLA-Sharing) is derived from it and also ships inside Salesforce/DialogStudio.
6. **Structured churn data is abundant and verified**: Cell2Cell (71,047 rows, 58 vars, Kaggle), KDD Cup 2009 Orange (50k×230 small / 50k×15,000 large; `orange_small_train.data.zip` on kdd.org returned HTTP 200, 8.4 MB today), Iranian churn (UCI, 3,150×13, CC BY 4.0 — notably includes a **Complaints** feature), Telecom Italia Milano CDR (Harvard Dataverse, ODbL, verified via Dataverse API).
7. **Synthetic transcript generation is not just viable but structurally necessary** for this project, and there is prior art to imitate: NebulaByte's e-commerce set demonstrates the "conversation + controlled metadata labels (sentiment, issue category, complexity, agent experience)" pattern; talkmap demonstrates telecom-domain scale.

---

## Detailed Analysis

### Category 1 — Call-centre transcripts / customer-service dialogues

| Dataset | URL | Licence | Size | Labels | Verified |
|---|---|---|---|---|---|
| talkmap/telecom-conversation-corpus | https://huggingface.co/datasets/talkmap/telecom-conversation-corpus | MIT | 3.73M rows ≈ 200k convs, 738 MB | none (speaker, timestamp, text only) | Yes (page fetched) |
| Salesforce/DialogStudio | https://huggingface.co/datasets/Salesforce/dialogstudio | Apache-2.0 (per-subset originals apply) | 52.6 GB, ~80 datasets incl. TweetSumm | per-subset (summaries, intents, states) | Yes (page fetched; gated — accept terms) |
| TweetSumm (standalone) | https://github.com/guyfe/Tweetsumm | CDLA-Sharing-1.0 | 1,100 dialogs, human extractive+abstractive summaries | summaries | Yes (repo fetched) |
| ABCD (Action-Based Conversations) | https://github.com/asappresearch/abcd | MIT | 10k+ dialogues (`abcd_v1.1.json.gz` in repo) | 55 intents/subflows, 30 agent actions, slot values | Yes (repo fetched) |
| MultiWOZ 2.2 | https://github.com/budzianowski/multiwoz | MIT | ~10k dialogues | belief states, dialogue acts, goals | Yes (repo fetched) |
| Kaggle: Call Center Transcripts Dataset (oleksiymaliovanyy) | https://www.kaggle.com/datasets/oleksiymaliovanyy/call-center-transcripts-dataset | unverified (page live) | CSV; call type, sentiment, transcript | call type (inquiry/complaint/technical), sentiment (neutral/angry/frustrated) | Page confirmed live; row count/licence not visible without login |
| AIxBlock/92k-real-world-call-center-scripts-english | https://huggingface.co/datasets/AIxBlock/92k-real-world-call-center-scripts-english | CC BY-NC 4.0 | 91,706 real transcripts (~10.5k audio hours), 1.4 GB, PII-redacted | domain/topic/accent tags, word timestamps | Yes (page fetched) |
| Kaggle: TelecomAgentCustomerInteractionText (avinashok) | https://www.kaggle.com/datasets/avinashok/telecomagentcustomerinteractiontext | — | **4 kB** — toy | — | Live but effectively unusable (too small) |

**Suitability:**
- **(a) LLM feature-extraction input:** talkmap is ideal — telecom-specific, conversational, long enough to extract sentiment trajectory, issue type, resolution, escalation cues. AIxBlock adds real-world messiness (ASR noise, disfluencies) if you want robustness testing, but is CC BY-NC (fine for a personal project). ABCD is excellent secondary input because its action/intent annotations let you *validate* LLM-extracted "agent action" features against ground truth. MultiWOZ is a **domain mismatch** (hotels/restaurants/trains — no telecom, no complaints); only useful for dialogue-state-tracking method references, not for this pipeline.
- **(b) Propensity-model training data:** none of these carry churn/risk outcomes. talkmap/AIxBlock have no labels at all; ABCD's labels are procedural, not risk. Labels must be attached synthetically or by proxy.

### Category 2 — Real telecom customer complaint narratives

| Dataset | URL | Licence | Size | Text? | Labels | Verified |
|---|---|---|---|---|---|---|
| Comcast Consumer Complaints (Kaggle, archaeocharlie) | https://www.kaggle.com/datasets/archaeocharlie/comcastcomplaints | unspecified (scraped public complaints) | FCC file: 2,224 rows (header verified via GitHub mirror); ConsumerAffairs file: full narrative reviews | FCC file: short titles only; ConsumerAffairs file: full narratives | FCC file: Status (Open/Closed/Pending/Solved), Received Via, geo; ConsumerAffairs: rating, no labels | Yes (page title + raw CSV header + GitHub corroboration) |
| FCC CGB Consumer Complaints | https://opendata.fcc.gov/Consumer/CGB-Consumer-Complaints-Data/3xyp-aqkj | US Public Domain | 3,586,045 rows, nightly updates | **No narrative text** — verified via Socrata API metadata | Form (Phone/Internet/TV), Method, Issue category, geo, dates | Yes (API metadata fetched) |
| Ofcom (UK) | https://www.ofcom.org.uk (quarterly complaints publications) | OGL-style | quarterly league tables | **No** — volumes per provider per 100k customers only | provider, service, volume | Confirmed via multiple 2026 secondary sources |

**Notes:** CFPB has narrative complaints but is finance-only — out of scope. No state-level telecom complaint corpus with narratives surfaced. **Implication:** the ConsumerAffairs Comcast narratives are the only real telecom long-form complaint text; FCC data serves as an issue-category prior (which issue types dominate, seasonality) to make synthetic generation and routing simulation realistic.

**Suitability:** (a) ConsumerAffairs narratives are good real-world input for pain-point extraction validation (angry, unstructured, telecom-specific). (b) Status field in the FCC-2015 Comcast file gives a weak "unresolved" proxy label; nothing here supports churn propensity directly.

### Category 3 — Structured telecom churn/usage data (beyond IBM Telco)

| Dataset | URL | Licence | Size | Labels | Verified |
|---|---|---|---|---|---|
| Cell2Cell (Duke/Teradata) | https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom | unspecified (academic CRM-centre origin) | 71,047 rows × 58 vars (usage, demographics, payment; ~28.6% churn in train) | churn (binary) | Yes (page title + multiple corroborating sources); newer variant: kaggle.com/datasets/jpacse/telecom-churn-new-cell2cell-dataset |
| KDD Cup 2009 (Orange) | https://kdd.org/kdd-cup/view/kdd-cup-2009/Data | competition terms | 50k train + 50k test; small = 230 vars, large = 15,000 vars (anonymised) | churn, appetency, upselling (binary) | **Yes — download verified: HTTP 200, 8.4 MB zip, today** |
| Iranian Churn | https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset | CC BY 4.0 | 3,150 rows × 13 features | churn; features include **Complaints**, Call Failure, usage, Customer Value | Yes (page fetched) |
| Telecom Italia Milano CDR | https://doi.org/10.7910/DVN/EGZHFV | ODbL 1.0 | 61 daily files, Nov 2013–Jan 2014, 10-min × 100×100 grid (SMS/call/internet activity) | none (activity aggregates) | Yes (Dataverse API fetched; v1.3 released) |

**Suitability:** (a) Not text — irrelevant as LLM input. (b) Cell2Cell is the best propensity-training base: realistic scale, class imbalance, rich behavioural features, widely benchmarked (published AUCs to compare against). Orange KDD is great for feature-selection practice but fully anonymised variable names limit interpretability (bad for a portfolio piece about explainable risk scoring). Iranian churn is small but uniquely contains a **complaint count** feature — a natural bridge variable between the text world and the churn world. Milano CDR is network-level, not customer-level — skip for propensity; only useful if you wanted geo/load simulation.

### Category 4 — Telecom support on social media

**Customer Support on Twitter** — https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter — **live** (page verified), ~3M tweets/replies, **CC BY-NC-SA 4.0** (commercial use requires contacting stuart@thoughtvector.io). Structure: tweet_id, author_id (brand handle or anonymised user), inbound flag, text, response_tweet_id — threads reconstructable into dialogues.

Telecom/cable brands confirmed present with approximate volumes (from published EDAs of the dataset): **sprintcare** (~25,770), **TMobileHelp** (~36,552), **Ask_Spectrum** (~32,177), **VerizonSupport** (present, similar order of magnitude), **comcastcares** (present). That yields a telecom subset comfortably >100k tweets, i.e. tens of thousands of reconstructable support dialogues.

**Suitability:** (a) Strong real-text input — short, angry, unresolved-thread dynamics; TweetSumm gives 1,100 gold summaries on exactly these threads to benchmark your LLM extraction. (b) No churn labels, but decent proxies exist: expressed cancellation intent ("switching to…"), thread abandonment, escalation to DM, response latency.

### Synthetic transcript generation — viability

**Verdict: viable, and the right primary strategy for the label problem.** Evidence:
- **talkmap** proves LLM-generated telecom conversations at 200k scale are publishable and usable (MIT).
- **NebulaByte/E-Commerce_Customer_Support_Conversations** (https://huggingface.co/datasets/NebulaByte/E-Commerce_Customer_Support_Conversations, 1,000 convs, gpt-3.5-generated) demonstrates the exact pattern needed: each conversation is generated *conditioned on* metadata (issue area/category, customer sentiment, issue complexity, agent experience) — those conditioning fields then serve as ground-truth labels for extraction. Wrong domain, right blueprint.
- **Bitext customer-support dataset** (https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset, 26,872 pairs, CDLA-Sharing-1.0, 27 intents) — hybrid-synthetic; useful as an intent taxonomy seed, though single-turn Q/A rather than full calls.

**Key design move:** condition generation on *real churn records*. Sample customers from Cell2Cell/IBM Telco, map their features (tenure, complaints, overage, contract type, churn outcome) into a persona + scenario prompt, and generate the call transcript. The churn label — and every conditioning attribute — transfers to the transcript as exact ground truth for the 30+ extracted features and the 0–10 risk score. This is the only way to get transcript↔churn pairs at all, since no public dataset provides them. Known risks: LLM-generated calls are too clean/polite (mitigate with style/persona randomisation, injected disfluencies, ASR-noise augmentation sampled from AIxBlock patterns) and circularity if the same model generates and extracts (mitigate by using different model families for generation vs extraction, and by validating extraction on real text — Twitter/Comcast).

---

## Recommendations — Top 3 dataset combinations

### #1 (Recommended): Structured-churn-seeded synthetic transcripts + real-text validation
- **Propensity backbone:** Cell2Cell (71k, real churn labels) — train/benchmark the 0–10 scorer on structured features.
- **Transcript layer:** LLM-generated calls conditioned on sampled Cell2Cell/IBM-Telco customer rows (NebulaByte-style controlled metadata → exact ground truth for all 30+ features AND risk). Reuse talkmap (MIT) as few-shot style reference and as bulk unlabeled realism data.
- **Validation layer:** run the extraction prompts on real text — Twitter telecom threads + Comcast ConsumerAffairs narratives — and human-spot-check, so you can show the extractor generalises beyond synthetic.
- **Why it wins:** it is the only combination where transcript-level ground truth for *risk* exists by construction; every stage of the pipeline gets a measurable target; licences are clean (MIT + CC BY 4.0 + academic); and the routing simulation can be calibrated with FCC issue-category frequencies. This directly addresses the stated hardest problem.

### #2: talkmap corpus + LLM weak supervision + separate Cell2Cell scorer
Use talkmap's 200k telecom conversations as the primary input; label them with an LLM ensemble (weak supervision) for issue type/sentiment/escalation; train the propensity model separately on Cell2Cell and join the two via simulated customer-to-call assignment. **Strength:** maximum transcript volume and domain fit with zero generation cost. **Weakness:** all transcript labels are model-produced with no ground truth — you can never quantify extraction accuracy, and the transcript→risk join is artificial.

### #3: All-real combination — Twitter telecom subset + TweetSumm + Comcast narratives
Reconstruct ~50k+ telecom support dialogues from the Twitter dataset (sprintcare, TMobileHelp, Ask_Spectrum, VerizonSupport, comcastcares); use TweetSumm's 1,100 gold summaries to benchmark extraction; use Comcast narratives + FCC categories for the pain-point taxonomy; define risk proxies (cancellation intent, unresolved thread, escalation). **Strength:** fully real language — most credible pain-point findings. **Weakness:** weakest risk labels (proxies only), short-text rather than call-length interactions, and CC BY-NC-SA licence limits any future commercial reuse.

**Bottom line:** Build #1, borrow #2's talkmap corpus for style grounding, and keep #3's Twitter subset as the external-validity chapter. This gives a defensible answer to "where did your risk labels come from?" — inherited from real churn outcomes via conditioned synthesis, validated on real text.

---

## Sources

All verified 2026-07-24 unless noted:

- https://huggingface.co/datasets/talkmap/telecom-conversation-corpus (fetched)
- https://huggingface.co/datasets/Salesforce/dialogstudio (fetched)
- https://github.com/guyfe/Tweetsumm (fetched)
- https://github.com/asappresearch/abcd (fetched)
- https://github.com/budzianowski/multiwoz (fetched)
- https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter (title verified; details via search corroboration)
- https://www.kaggle.com/datasets/oleksiymaliovanyy/call-center-transcripts-dataset (title verified)
- https://huggingface.co/datasets/AIxBlock/92k-real-world-call-center-scripts-english (fetched)
- https://huggingface.co/datasets/NebulaByte/E-Commerce_Customer_Support_Conversations (fetched)
- https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset (fetched)
- https://www.kaggle.com/datasets/archaeocharlie/comcastcomplaints (title verified; CSV header verified via GitHub mirror kuhimans/Comcast-Telecom-Consumer-Complaints-Analysis; ConsumerAffairs file corroborated via GitHub repo ManickDA/Consumer-complaints-telecom-company-)
- https://opendata.fcc.gov/Consumer/CGB-Consumer-Complaints-Data/3xyp-aqkj (Socrata metadata API fetched: 3,586,045 rows, no narrative column)
- https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom (title verified; specs corroborated by published papers)
- https://kdd.org/kdd-cup/view/kdd-cup-2009/Data (fetched; orange_small_train.data.zip HTTP 200, 8.4 MB)
- https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset (fetched)
- https://doi.org/10.7910/DVN/EGZHFV — Telecom Italia Milano (Dataverse API fetched; v1.3, ODbL)
- Ofcom complaints format: broadbandswitch.uk, gocompare.com, theregister.com Q3-2025/Q4-2025 coverage (secondary)
- Twitter brand volumes: github.com/yash9516/Customer_Support_Analysis and related EDAs (secondary)

## Confidence & Limitations

- **High confidence:** existence/licence/size of all HuggingFace, UCI, GitHub, kdd.org, Dataverse and FCC items — pages or APIs fetched directly today. KDD Cup 2009 download link functionally verified (HTTP 200).
- **Medium confidence:** Kaggle dataset details (rows, licence, last-update). Kaggle renders client-side, so only page titles were directly verifiable; sizes/licences (e.g. Customer Support on Twitter CC BY-NC-SA 4.0, Cell2Cell 71,047×58) come from corroborating secondary sources and could drift. Before committing, run `kaggle datasets metadata <slug>` with an authenticated Kaggle CLI.
- **Medium confidence:** Twitter telecom brand volumes are from third-party EDAs of the dataset, not recomputed; VerizonSupport/comcastcares exact counts unverified.
- **Unresolved:** whether DialogStudio's HF loader works cleanly on current `datasets` versions (page notes viewer issues; repo suggests GitHub fallback) — budget an hour for loader friction or pull TweetSumm from the standalone repo instead. OpenML mirror of KDD Cup 2009 (d/1112) responded with a redirect but was not fully verified; the kdd.org primary source suffices.
- **Not found anywhere:** real call transcripts paired with churn outcomes, and any narrative-bearing government telecom complaint corpus (FCC = categories only; Ofcom = volumes only). These gaps are structural, which is why the synthetic-bridge recommendation stands.
