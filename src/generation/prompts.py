"""Prompt construction for synthetic call-transcript generation.

Style-referenced on the talkmap corpus; leakage-guarded (the transcript must
never state the churn outcome or any score).
"""

import pandas as pd

SYSTEM = """You write realistic telecom customer-support call transcripts for \
ML training data. You write ONLY the transcript — alternating `agent:` and \
`customer:` lines — nothing else. Realism rules:
- Natural speech: disfluencies (um, uh, sorry—, you know), interruptions, \
repetitions, occasional small-talk. Not too clean or polite.
- The agent follows a plausible support flow: greeting, identity check, \
probing, troubleshooting/actions, wrap-up.
- 14-30 turns total.
- NEVER mention churn, cancellation probability, risk scores, or this being \
synthetic. The customer may voice frustration or vague intent consistent \
with the brief, but never announces a decision about leaving unless the \
brief's frustration is 'escalating' AND severity >= 8 (then a threat like \
"I'm seriously thinking of switching" is allowed at most once).
- Use the brand name "Union Mobile" for the carrier."""

DOMAIN_HINTS = {
    "network": "dropped calls, dead zones, slow data, poor reception (use the dropped/blocked call counts from the facts)",
    "billing": "bill higher than expected, overage charges, confusing fees, promo expiry (use overage minutes / monthly revenue from the facts)",
    "support": "prior unresolved contacts, long holds, being transferred, promised callbacks that never came (use the customer-care call count)",
    "product": "aging or faulty handset, features not working, wanting an upgrade (use equipment age in days)",
    "self_service": "app or website problems — login failures, payment page errors, chat bot loops",
}


def style_exemplar(talkmap_sample: pd.DataFrame, conversation_idx: int = 0) -> str:
    """One real talkmap conversation, truncated, as a style few-shot."""
    conv_ids = talkmap_sample["conversation_id"].unique()
    conv = talkmap_sample[
        talkmap_sample["conversation_id"] == conv_ids[conversation_idx % len(conv_ids)]
    ]
    lines = [f"{r.speaker}: {r.text}" for r in conv.itertuples()][:14]
    return "\n".join(lines)


def build_prompt(scenario: dict, exemplar: str) -> str:
    f = scenario["facts"]
    domain_lines = "\n".join(
        f"- {d}: {DOMAIN_HINTS[d]}" for d in scenario["domains"]
    )
    return f"""Write one call transcript to this brief.

CUSTOMER BRIEF (ground truth for conditioning — do not restate it verbatim):
- Tenure: {f['months_in_service']} months. Monthly bill: ~${f['monthly_revenue']:.0f}. Occupation: {f['occupation']}.
- Recent overage minutes: {f['overage_minutes']:.0f}. Dropped/blocked calls last month: {f['dropped_blocked_calls']:.0f}.
- Prior customer-care calls: {f['customer_care_calls']:.0f}. Handset age: {f['equipment_days']} days.
- Persona: {scenario['persona']}. Frustration trend across the call: {scenario['frustration_trend']}.
- Severity of the underlying problem: {scenario['severity']}/10.

CALL COVERS these issue domain(s) — the customer raises ONLY these as problems;
facts unrelated to them are background colour and must not become complaints:
{domain_lines}

OUTCOME: the issue is {"NOT resolved by the end of the call — the agent offers a follow-up or escalation that the customer is skeptical about" if scenario['unresolved'] else "resolved or credibly addressed by the end of the call"}.
{"This is a REPEAT contact — the customer references having called before about this." if scenario['repeat_contact'] else "This is the customer's first contact about this issue."}

STYLE REFERENCE (match the register and rhythm, not the content):
{exemplar}

Write the transcript now."""
