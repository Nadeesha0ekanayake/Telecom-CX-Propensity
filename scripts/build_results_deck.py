"""Build TPG_Customer_Experience_Analytics_Results.pptx — the concept deck's
structure and design system, populated with the measured results of the build.

Design tokens from the TPG deck style guide (navy/magenta system, Calibri,
16:9, sharp LIGHT cards with accent bars). The original concept deck is
never modified.

Run: .venv/bin/python scripts/build_results_deck.py
"""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

NAVY = RGBColor(0x10, 0x1B, 0x3D)
MAGENTA = RGBColor(0xE6, 0x00, 0x7E)
BLUE = RGBColor(0x1B, 0x3A, 0x8A)
LIGHT = RGBColor(0xF4, 0xF6, 0xFB)
GREY = RGBColor(0x55, 0x5F, 0x73)
LAVENDER = RGBColor(0xB9, 0xC4, 0xE0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CRIT = RGBColor(0xC8, 0x1E, 0x5A)
HIGHC = RGBColor(0xE0, 0x6A, 0x2C)
MED = RGBColor(0xD9, 0xA4, 0x41)
GOOD = RGBColor(0x2E, 0x9E, 0x7B)

FONT = "Calibri"
W, H = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


def slide():
    return prs.slides.add_slide(BLANK)


def rect(s, x, y, w, h, color, line=False):
    from pptx.enum.shapes import MSO_SHAPE
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    if line:
        sh.line.color.rgb = LAVENDER
        sh.line.width = Pt(0.75)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def tb(s, x, y, w, h, runs, size=12, color=GREY, bold=False, align=PP_ALIGN.LEFT,
       space_after=4, line_spacing=1.0):
    """runs: str, or list of paragraphs; each paragraph str or list of (text, dict) runs."""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    if isinstance(runs, str):
        runs = [runs]
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if isinstance(para, str):
            para = [(para, {})]
        for text, kw in para:
            r = p.add_run()
            r.text = text
            r.font.name = FONT
            r.font.size = Pt(kw.get("size", size))
            r.font.bold = kw.get("bold", bold)
            r.font.italic = kw.get("italic", False)
            r.font.color.rgb = kw.get("color", color)
    return box


def header(s, eyebrow, title):
    rect(s, 0, 0, 13.333, 1.45, NAVY)
    rect(s, 0, 1.45, 13.333, 0.06, MAGENTA)
    tb(s, 0.60, 0.20, 12.1, 0.30, eyebrow.upper(), size=13, color=MAGENTA, bold=True)
    tb(s, 0.60, 0.55, 12.1, 0.80, title, size=28, color=WHITE, bold=True)


def card(s, x, y, w, h, accent=MAGENTA):
    rect(s, x, y, w, h, LIGHT)
    rect(s, x, y, 0.10, h, accent)


def card_titled(s, x, y, w, h, title, accent=BLUE):
    rect(s, x, y, w, h, LIGHT)
    rect(s, x, y, w, 0.42, accent)
    tb(s, x + 0.15, y + 0.06, w - 0.3, 0.32, title, size=13, color=WHITE, bold=True)


def footer_note(s, text):
    card(s, 0.60, 6.55, 12.13, 0.62)
    tb(s, 0.90, 6.66, 11.6, 0.44, text, size=12, color=BLUE, bold=True)


def hbar(s, x, y, w_max, frac, color, label, value, lw=2.2):
    tb(s, x, y - 0.03, lw, 0.3, label, size=11, color=GREY)
    rect(s, x + lw, y, max(w_max * frac, 0.03), 0.24, color)
    tb(s, x + lw + w_max * frac + 0.08, y - 0.03, 1.2, 0.3, value, size=11, color=NAVY, bold=True)


# ---------------------------------------------------------------- 1 · title
s = slide()
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, 0, 4.62, 13.333, 0.06, MAGENTA)
tb(s, 0.9, 2.4, 11.5, 0.4, "CUSTOMER EXPERIENCE ANALYTICS", size=15, color=MAGENTA, bold=True)
tb(s, 0.9, 2.85, 11.5, 1.2, "From Concept to Working System", size=44, color=WHITE, bold=True)
tb(s, 0.9, 3.95, 11.5, 0.5, "The interview architecture, built end-to-end: 2,000 calls  →  LLM extraction  →  propensity scoring  →  routing",
   size=17, color=LAVENDER)
tb(s, 0.9, 4.85, 11.5, 0.4, "Nadeesha Ekanayake   |   Personal build on public data   |   companion to the concept deck",
   size=13, color=LAVENDER)

# ------------------------------------------------------------- 2 · contents
s = slide()
header(s, "Contents", "What was built, what was measured")
items = [
    ("01", "Data & Understanding", "Real datasets · pain-point taxonomy · the transcripts-with-outcomes gap"),
    ("02", "The Pipeline As Built", "Synthetic bridge · architecture · extraction with ground truth"),
    ("03", "Measured Results", "Extraction accuracy · model AUC & calibration · routing lift"),
    ("04", "Learnings & Honest Caveats", "DistilBERT claim tested · signal recovery vs uplift · what $17 buys"),
]
for i, (num, t, d) in enumerate(items):
    y = 1.95 + i * 1.28
    card(s, 0.60, y, 12.13, 1.08)
    tb(s, 0.90, y + 0.18, 0.9, 0.7, num, size=28, color=MAGENTA, bold=True)
    tb(s, 1.95, y + 0.14, 10.5, 0.4, t, size=17, color=NAVY, bold=True)
    tb(s, 1.95, y + 0.55, 10.5, 0.4, d, size=12, color=GREY)

# ----------------------------------------------------- 3 · build at a glance
s = slide()
header(s, "The build at a glance", "Everything in the concept deck, now with receipts")
stats = [
    ("4", "public datasets", "71k churn-labelled customers · 220k telecom conversations · 5.6k complaints · 75k support threads", BLUE),
    ("2,000", "synthetic call transcripts", "generated conditioned on real customers — zero churn leakage, exact ground truth per call", MAGENTA),
    ("86–95%", "extraction accuracy", "8 signals per call via strict-schema LLM extraction, validated against ground truth", GOOD),
    ("2.5×", "routing lift", "risk-ranked triage vs random, at any capacity — 94.6% churner capture at 40% capacity", CRIT),
]
for i, (big, t, d, c) in enumerate(stats):
    x = 0.60 + (i % 2) * 6.22
    y = 1.90 + (i // 2) * 2.15
    card(s, x, y, 5.91, 1.95, accent=c)
    tb(s, x + 0.3, y + 0.18, 5.3, 0.7, big, size=32, color=c, bold=True)
    tb(s, x + 0.3, y + 0.88, 5.3, 0.35, t, size=14, color=NAVY, bold=True)
    tb(s, x + 0.3, y + 1.24, 5.3, 0.65, d, size=11, color=GREY)
footer_note(s, "Total API spend: ~$17.  One person + an AI coding agent, three sessions.")

# ------------------------------------------------ 4 · signals, now measured
s = slide()
header(s, "Stage 1 · Signals — measured", "The pain-signal universe, quantified on real complaint text")
tb(s, 0.60, 1.70, 12.1, 0.4, "Domain share of 5,628 real long-form telecom complaints (lexicon classifier, NMF-validated):",
   size=13, color=GREY)
dist = [("Billing", 0.428, MAGENTA), ("Support experience", 0.232, BLUE),
        ("Network quality", 0.156, GOOD), ("Product / device", 0.149, MED),
        ("Self-service", 0.013, LAVENDER)]
for i, (lab, v, c) in enumerate(dist):
    hbar(s, 0.90, 2.25 + i * 0.44, 6.0, v / 0.45, c, lab, f"{v:.1%}")
card_titled(s, 0.60, 4.75, 5.9, 1.55, "Churn intent by pain domain")
tb(s, 0.85, 5.30, 5.5, 0.9, [
    [("Billing 10.7%  ·  Support 9.9%", {"bold": True, "color": NAVY}),
     ("  — ~3× network (3.6%).", {})],
    "People leave over money and treatment, not outages.",
], size=12)
card_titled(s, 6.80, 4.75, 5.93, 1.55, "Compounding confirmed")
tb(s, 7.05, 5.30, 5.5, 0.9, [
    [("87% of serious complaints span 2+ domains", {"bold": True, "color": NAVY})],
    "The deck's compounding-risk thesis (slide 6) holds in real data.",
], size=12)

# -------------------------------------------- 5 · the data gap & the bridge
s = slide()
header(s, "The data problem", "No public dataset pairs transcripts with churn — so we built the bridge")
card_titled(s, 0.60, 1.80, 3.9, 4.4, "REAL: structured", accent=BLUE)
tb(s, 0.85, 2.40, 3.4, 3.6, [
    [("Cell2Cell", {"bold": True, "color": NAVY, "size": 13})],
    "71,047 customers × 58 attributes",
    "Real churn labels (28.8%)",
    "Dropped calls, overages, care calls, tenure, equipment age…",
], size=12, space_after=8)
card_titled(s, 4.72, 1.80, 3.9, 4.4, "SYNTHETIC: the bridge", accent=MAGENTA)
tb(s, 4.97, 2.40, 3.4, 3.6, [
    [("2,000 call transcripts", {"bold": True, "color": NAVY, "size": 13})],
    "Generated conditioned on each customer's real attributes + outcome",
    "Leakage-guarded: churn never stated",
    "Every conditioning label saved as exact ground truth",
], size=12, space_after=8)
card_titled(s, 8.84, 1.80, 3.9, 4.4, "REAL: validation text", accent=GOOD)
tb(s, 9.09, 2.40, 3.4, 3.6, [
    [("Comcast + Twitter", {"bold": True, "color": NAVY, "size": 13})],
    "5.6k complaint narratives",
    "75k reconstructed support threads (T-Mobile, Comcast, Spectrum, Sprint, Verizon)",
    "Keeps the extractor honest on real language",
], size=12, space_after=8)
footer_note(s, "The bridge gives measurable ground truth at every pipeline stage — the property no public dataset offers.")

# ------------------------------------------------- 6 · architecture as built
s = slide()
header(s, "Architecture — as built", "The concept's boxes, replaced with what actually ran")
steps = [
    ("DATA", "Cell2Cell 71k\n+ 3 real text corpora", BLUE),
    ("GENERATE", "Claude Sonnet 5\nBatch API · $14.09", MAGENTA),
    ("EXTRACT", "Claude Haiku 4.5\nstrict JSON schema · ~$2", MAGENTA),
    ("MODEL", "49 features → LightGBM\n→ Platt calibration", BLUE),
    ("ROUTE", "0–10 score → 4 tiers\n→ 5 domain squads", CRIT),
]
xw = 2.32
for i, (t, d, c) in enumerate(steps):
    x = 0.60 + i * (xw + 0.24)
    card_titled(s, x, 2.0, xw, 2.1, t, accent=c)
    tb(s, x + 0.15, 2.60, xw - 0.3, 1.4, d, size=11, color=GREY)
    if i < 4:
        tb(s, x + xw - 0.02, 2.75, 0.4, 0.4, "→", size=20, color=MAGENTA, bold=True)
card(s, 0.60, 4.45, 12.13, 1.75)
tb(s, 0.90, 4.60, 11.6, 1.5, [
    [("Differences from the concept deck — deliberate:  ", {"bold": True, "color": NAVY})],
    "•  Direct Claude API instead of Bedrock (same models, simpler auth for a personal build)  ·  Batch API halves cost",
    "•  Classifier → Platt calibration → score (the concept's 'Platt-scaled regressor' was a category error — fixed in code)",
    "•  Feedback loop realised as validation-against-ground-truth rather than monthly retraining (no production traffic)",
], size=12, space_after=5)

# ----------------------------------------------- 7 · extraction results
s = slide()
header(s, "Stage 3B · LLM extraction — measured", "8 signals per call, validated against exact ground truth")
rows = [("Primary issue domain", "86.5%"), ("Unresolved at call end", "95.2%"),
        ("Leave intent", "94.5%"), ("Repeat contact", "93.4%"),
        ("Frustration (within one class)", "~92%"), ("Severity ↔ sentiment corr", "0.55")]
card_titled(s, 0.60, 1.85, 5.9, 4.35, "Accuracy vs ground truth (n=1,977)")
for i, (lab, v) in enumerate(rows):
    y = 2.50 + i * 0.60
    tb(s, 0.90, y, 4.1, 0.35, lab, size=12.5, color=GREY)
    tb(s, 4.95, y, 1.3, 0.35, v, size=13, color=NAVY, bold=True)
card_titled(s, 6.80, 1.85, 5.93, 2.0, "Cost & reliability", accent=GOOD)
tb(s, 7.05, 2.45, 5.4, 1.3, [
    [("~$2 for 2,000 calls", {"bold": True, "color": NAVY}), ("  (~$0.001/call, Haiku + Batch API)", {})],
    [("0 schema failures", {"bold": True, "color": NAVY}), ("  — structured outputs guarantee valid JSON", {})],
], size=12, space_after=6)
card_titled(s, 6.80, 4.05, 5.93, 2.15, "The extractor audited the labels", accent=MAGENTA)
tb(s, 7.05, 4.65, 5.4, 1.45, [
    "Nine pilot 'false positives' on leave intent were the extractor being RIGHT — the rule-based label regex missed 'switching carriers' phrasing.",
    [("LLM extraction is strong enough to audit rule-based labelling.", {"bold": True, "color": NAVY})],
], size=12, space_after=6)

# ------------------------------------------------ 8 · model results
s = slide()
header(s, "Stage 4 · Propensity models — measured", "LightGBM → Platt calibration → 0–10 risk score")
card_titled(s, 0.60, 1.85, 5.9, 2.6, "AUC by feature set (held-out 25%)")
mrows = [("Structured only (real benchmark)", "0.662", BLUE),
         ("LLM transcript features only", "0.844", GREY),
         ("Combined (49 features)", "0.892", MAGENTA)]
for i, (lab, v, c) in enumerate(mrows):
    y = 2.50 + i * 0.60
    tb(s, 0.90, y, 4.3, 0.35, lab, size=12.5, color=GREY)
    tb(s, 5.05, y, 1.2, 0.35, v, size=15, color=c, bold=True)
card_titled(s, 0.60, 4.65, 5.9, 1.55, "Read honestly", accent=HIGHC)
tb(s, 0.85, 5.20, 5.4, 0.85, [
    "0.662 matches published Cell2Cell results. The jump to 0.892 is SIGNAL RECOVERY through the synthetic pipeline — not a real-world uplift claim.",
], size=11.5)
card_titled(s, 6.80, 1.85, 5.93, 4.35, "Calibration — score band vs actual churn")
bands = [("0–2", 0.02, GOOD, 877), ("2–4", 0.08, GOOD, 317), ("4–6", 0.52, MED, 64),
         ("6–8", 0.96, HIGHC, 362), ("8–10", 0.99, CRIT, 380)]
for i, (b, v, c, n) in enumerate(bands):
    y = 2.55 + i * 0.62
    tb(s, 7.05, y - 0.02, 0.9, 0.3, b, size=12, color=GREY, bold=True)
    rect(s, 7.95, y, max(3.4 * v, 0.05), 0.26, c)
    tb(s, 11.45, y - 0.02, 1.2, 0.3, f"{v:.0%}  (n={n})", size=10.5, color=NAVY, bold=True)
tb(s, 7.05, 5.80, 5.4, 0.35, "Monotone and sharp — a 9 means 99%, a 1 means 2%.", size=11.5, color=BLUE, bold=True)

# ------------------------------------------- 9 · routing demo (slide 10 real)
s = slide()
header(s, "Stage 4B · Routing — the five-customer demo, for real", "Actual scored customers, tiers, squads and SHAP 'why'")
demo = [
    ("A", "9.5", "CRITICAL", "billing squad — immediate senior agent", "billing (+0.49) + support (+0.45)", CRIT),
    ("B", "8.4", "HIGH", "product squad — priority queue < 1 hr", "product-led, single-domain", HIGHC),
    ("C", "7.8", "MEDIUM", "billing squad — standard queue / outreach", "billing (+0.85) + support (+0.33)", MED),
    ("D", "7.2", "MEDIUM", "billing squad — standard queue / outreach", "billing (+1.10) + network (+0.85)", MED),
    ("E", "0.7", "LOW", "network squad — proactive chat education", "no meaningful risk contribution", GOOD),
]
for i, (cust, score, tier, action, why, c) in enumerate(demo):
    y = 1.85 + i * 0.92
    card(s, 0.60, y, 12.13, 0.78, accent=c)
    tb(s, 0.90, y + 0.10, 1.6, 0.55, [[(f"Customer {cust}", {"bold": True, "size": 13, "color": NAVY})]])
    tb(s, 2.55, y + 0.06, 1.3, 0.6, score, size=20, color=c, bold=True)
    tb(s, 3.75, y + 0.10, 1.5, 0.55, tier, size=12, color=c, bold=True)
    tb(s, 5.30, y + 0.10, 4.4, 0.55, action, size=11.5, color=GREY)
    tb(s, 9.80, y + 0.10, 2.8, 0.55, [[("why: ", {"bold": True, "color": BLUE, "size": 10.5}), (why, {"size": 10.5})]])
footer_note(s, "Every score is explainable per customer — SHAP contributions grouped into the five squad domains.")

# ---------------------------------------------- 10 · capacity experiment
s = slide()
header(s, "Operational impact — measured", "Risk-ranked triage vs random, at fixed intervention capacity")
caps = [("10%", 0.249), ("20%", 0.498), ("30%", 0.744), ("40%", 0.946)]
card_titled(s, 0.60, 1.85, 7.6, 4.35, "% of actual churners captured")
for i, (k, v) in enumerate(caps):
    y = 2.55 + i * 0.80
    tb(s, 0.90, y - 0.02, 1.5, 0.3, f"{k} capacity", size=12, color=GREY, bold=True)
    rect(s, 2.45, y, 4.6 * v, 0.27, MAGENTA)
    rect(s, 2.45, y + 0.31, 4.6 * float(k.strip('%')) / 100, 0.13, LAVENDER)
    tb(s, 7.15, y - 0.02, 1.2, 0.3, f"{v:.0%}", size=13, color=NAVY, bold=True)
tb(s, 2.45, 5.75, 5.5, 0.3, "magenta = risk-ranked   ·   lavender = random triage", size=10.5, color=GREY)
card_titled(s, 8.50, 1.85, 4.23, 2.0, "Lift", accent=CRIT)
tb(s, 8.75, 2.45, 3.7, 1.3, [
    [("2.5×", {"bold": True, "size": 30, "color": CRIT})],
    "more churners reached than random triage, at every capacity level",
], size=12)
card_titled(s, 8.50, 4.05, 4.23, 2.15, "Squads (real assignment)", accent=BLUE)
tb(s, 8.75, 4.62, 3.7, 1.5, [
    "billing 599 (62% churn) · product 492 · network 349 · support 294 · self-service 266",
    [("Billing squad owns the riskiest book", {"bold": True, "color": NAVY})],
], size=11.5, space_after=5)

# --------------------------------------- 11 · operational setup & workload
s = slide()
header(s, "Operational setup", "What the scores mean for staffing — workload per 1,000 customers / month")
card_titled(s, 0.60, 1.80, 7.35, 3.30, "Proactive workload by tier  (tier mix rescaled to 28.8% population churn)")
wl = [
    ("CRITICAL", "83 cases", "35 min — senior agent, within 24 h", "49 hrs", CRIT),
    ("HIGH", "55 cases", "20 min — priority call, within 1–2 days", "18 hrs", HIGHC),
    ("MEDIUM", "133 cases", "12 min — outreach call, within the week", "27 hrs", MED),
    ("LOW", "729 cases", "digital only — proactive chat & education, no agent time", "0 hrs", GOOD),
]
for i, (t, n, d, hrs, c) in enumerate(wl):
    y = 2.42 + i * 0.62
    rect(s, 0.90, y + 0.02, 0.14, 0.42, c)
    tb(s, 1.15, y, 1.35, 0.5, t, size=12, color=c, bold=True)
    tb(s, 2.50, y, 1.15, 0.5, n, size=12, color=NAVY, bold=True)
    tb(s, 3.65, y, 3.35, 0.5, d, size=10.5, color=GREY)
    tb(s, 7.05, y, 0.85, 0.5, hrs, size=12, color=NAVY, bold=True)
card_titled(s, 8.20, 1.80, 4.53, 3.30, "Staffing implication", accent=BLUE)
tb(s, 8.45, 2.40, 4.05, 2.6, [
    [("≈ 0.74 FTE", {"bold": True, "size": 26, "color": BLUE})],
    [("per 1,000 customers / month", {"bold": True, "color": NAVY})],
    "≈ 94 proactive hours, refreshed monthly with the scores.",
    [("Squad split of cases:  ", {"bold": True, "color": NAVY}),
     ("billing 45% · product 22% · network 16% · support 16% · self-service 1%", {})],
], size=11.5, space_after=6)
card(s, 0.60, 5.35, 12.13, 1.15, accent=HIGHC)
tb(s, 0.90, 5.47, 11.6, 0.95, [
    [("The thresholds are the resourcing lever.", {"bold": True, "color": NAVY})],
    "This tier mix inherits the synthetic sample's sharp score separation — real books will skew lower-risk. In production, thresholds are tuned so the CRITICAL+HIGH inflow matches the squad capacity you can actually fund (the concept deck's 'dynamic thresholds', now with a sizing method behind it).",
], size=11.5, space_after=4)

# --------------------------------------------- 12 · slide-20 claim tested
s = slide()
header(s, "The in-house alternative — claim tested", "Concept slide 20 said DistilBERT sentiment would be 'sufficient'. Is it?")
card_titled(s, 0.60, 1.85, 5.9, 4.35, "Correlation with true severity")
drows = [("LLM sentiment (Haiku)", 0.55, MAGENTA), ("DistilBERT, per-utterance mean", 0.35, BLUE),
         ("DistilBERT, whole-call blob", 0.22, LAVENDER)]
for i, (lab, v, c) in enumerate(drows):
    y = 2.60 + i * 0.85
    tb(s, 0.90, y - 0.28, 4.8, 0.3, lab, size=12, color=GREY)
    rect(s, 0.90, y, 7.2 * v, 0.28, c)
    tb(s, 0.98 + 7.2 * v, y - 0.02, 0.9, 0.3, f"{v:.2f}", size=12, color=NAVY, bold=True)
card_titled(s, 6.80, 1.85, 5.93, 2.0, "Verdict", accent=HIGHC)
tb(s, 7.05, 2.45, 5.4, 1.3, [
    [("Off-the-shelf: NOT supported.", {"bold": True, "color": NAVY})],
    "SST-2 was trained on movie reviews — support calls read 'negative' whether severity is 3 or 9.",
], size=12, space_after=5)
card_titled(s, 6.80, 4.05, 5.93, 2.15, "But the fix now exists", accent=GOOD)
tb(s, 7.05, 4.65, 5.4, 1.45, [
    "The build produced 2,000 labelled calls — exactly the fine-tuning set the in-house route needs.",
    [("DistilBERT strengths held up: $0, 72 s for 26.6k utterances, fully on-prem.", {"bold": True, "color": NAVY})],
], size=12, space_after=5)

# ------------------------------------------------------- 12 · learnings
s = slide()
header(s, "Learnings", "What building it taught that the concept couldn't")
learn = [
    ("Data reality", "No public transcripts-with-outcomes exist. The synthetic bridge (generate conditioned on real customers) is the workable pattern — with leakage guards and honest framing.", BLUE),
    ("LLMs audit labels", "The extractor found errors in the rule-based ground truth. Extraction quality is now high enough to QA human/rule labelling — a reusable pattern.", MAGENTA),
    ("Estimates drift", "Actual generation cost ran 1.7× the estimate (longer transcripts + tokenizer change). Dry-run cost gates and pilot-first spending caught it early.", HIGHC),
    ("Signal recovery ≠ uplift", "A synthetic pipeline can only prove the plumbing recovers injected signal. Claiming business uplift requires real calls paired with real outcomes.", GOOD),
]
for i, (t, d, c) in enumerate(learn):
    x = 0.60 + (i % 2) * 6.22
    y = 1.90 + (i // 2) * 2.25
    card_titled(s, x, y, 5.91, 2.05, t, accent=c)
    tb(s, x + 0.25, y + 0.58, 5.4, 1.35, d, size=12, color=GREY)

# ---------------------------------------------------- 13 · takeaways
s = slide()
header(s, "Key takeaways", "The concept deck's six claims, revisited with evidence")
takes = [
    ("1", "Propensity scoring works — calibrated 0–10 scores where a 9 means 99% churn and a 1 means 2%."),
    ("2", "A single LLM call extracts all unstructured signals — 8 signals, 86–95% accuracy, 0 schema failures, $0.001/call."),
    ("3", "The five-customer routing demo runs on real scored customers, each with a SHAP-explained 'why'."),
    ("4", "Technical rigour, corrected: classifier + Platt calibration + SHAP — the deck's regressor muddle fixed in code."),
    ("5", "The in-house DistilBERT claim did NOT survive testing off-the-shelf — and the build created the fine-tuning set that would fix it."),
    ("6", "Total cost of evidence: ~$17 and three sessions — the concept-to-prototype gap is smaller than the 16-week plan assumed."),
]
for i, (n, t) in enumerate(takes):
    y = 1.80 + i * 0.80
    card(s, 0.60, y, 12.13, 0.68)
    tb(s, 0.90, y + 0.10, 0.6, 0.5, n, size=18, color=MAGENTA, bold=True)
    tb(s, 1.60, y + 0.13, 10.9, 0.45, t, size=12.5, color=GREY)

# ---------------------------------------------------------- 14 · thank you
s = slide()
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, 0, 4.35, 13.333, 0.06, MAGENTA)
tb(s, 0.9, 3.2, 11.5, 1.0, "Thank You", size=44, color=WHITE, bold=True)
tb(s, 0.9, 4.55, 11.5, 0.5, "Repo: Telecom-CX-Propensity  ·  reports/ has the phase-by-phase evidence",
   size=14, color=LAVENDER)

out = "reports/TPG_Customer_Experience_Analytics_Results.pptx"
prs.save(out)
print(f"saved {len(prs.slides.slides if hasattr(prs.slides,'slides') else prs.slides._sldIdLst)} slides -> {out}")
