"""Extraction output schema — the deck's slide-8 'Bedrock' stage output.

Structured outputs guarantee the response validates against this schema.
"""

DOMAINS = ["network", "billing", "self_service", "support", "product"]

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "primary_issue_domain": {
            "type": "string",
            "enum": DOMAINS,
            "description": "The main problem domain the customer raises",
        },
        "secondary_issue_domain": {
            "anyOf": [{"type": "string", "enum": DOMAINS}, {"type": "null"}],
            "description": "A second distinct problem domain if present, else null",
        },
        "sentiment_score": {
            "type": "integer",
            "description": "Customer sentiment 0 (calm/positive) to 10 (furious)",
        },
        "frustration_trend": {
            "type": "string",
            "enum": ["low", "moderate", "high", "escalating"],
            "description": "Frustration level/trajectory across the call",
        },
        "repeat_contact": {
            "type": "boolean",
            "description": "True if the customer references prior contacts about this issue",
        },
        "unresolved": {
            "type": "boolean",
            "description": "True if the issue is NOT resolved or credibly addressed by call end",
        },
        "leave_intent": {
            "type": "boolean",
            "description": "True if the customer voices switching/cancelling intent",
        },
        "agent_responsiveness": {
            "type": "integer",
            "description": "How well the agent handled the call, 0 (poor) to 10 (excellent)",
        },
    },
    "required": [
        "primary_issue_domain", "secondary_issue_domain", "sentiment_score",
        "frustration_trend", "repeat_contact", "unresolved", "leave_intent",
        "agent_responsiveness",
    ],
    "additionalProperties": False,
}

EXTRACTION_SYSTEM = """You analyse telecom customer-support call transcripts and \
extract structured signals. Judge only from what is said in the transcript. \
Return the JSON object — no commentary."""


def extraction_prompt(transcript: str) -> str:
    return f"""Extract the signals from this support call transcript.

<transcript>
{transcript}
</transcript>"""
