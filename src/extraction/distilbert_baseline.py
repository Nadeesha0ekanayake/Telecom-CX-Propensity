"""DistilBERT sentiment baseline — the deck's slide-20 'in-house' alternative.

Runs pre-trained SST-2 DistilBERT over the customer-side text of each
transcript and compares against (a) generation ground truth and (b) the LLM
extractor, on accuracy and cost. Local, free, no API.

Usage:
  python -m src.extraction.distilbert_baseline --n 200
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

SYN = Path("data/synthetic")
OUT = Path("data/processed")

MODEL = "models/distilbert-sst2"  # local dir (HF CDN blocks anonymous downloads)


def customer_text(transcript: str) -> str:
    lines = [
        l.split(":", 1)[1].strip()
        for l in transcript.splitlines()
        if re.match(r"^customer:", l, re.I)
    ]
    return " ".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()

    from transformers import pipeline

    rows = [json.loads(l) for l in open(SYN / "transcripts.jsonl")]
    gt = {json.loads(l)["custom_id"]: json.loads(l) for l in open(SYN / "ground_truth.jsonl")}
    if args.n:
        rows = rows[: args.n]

    clf = pipeline("sentiment-analysis", model=MODEL, truncation=True, max_length=512)

    t0 = time.time()
    results = []
    for r in rows:
        text = customer_text(r["transcript"])
        pred = clf(text)[0]
        # map to a 0-10 'negativity' score comparable to the LLM sentiment scale
        neg = pred["score"] if pred["label"] == "NEGATIVE" else 1 - pred["score"]
        results.append({"custom_id": r["custom_id"], "label": pred["label"],
                        "confidence": pred["score"], "neg_score_0_10": round(neg * 10, 2)})
    elapsed = time.time() - t0

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "distilbert_sentiment.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # correlation with GT severity
    sev = [gt[r["custom_id"]]["severity"] for r in results]
    neg = [r["neg_score_0_10"] for r in results]
    print(f"n={len(results)} | {elapsed:.1f}s total ({elapsed/len(results)*1000:.0f} ms/call) | cost: $0")
    print(f"corr(GT severity, DistilBERT negativity): {np.corrcoef(sev, neg)[0,1]:.2f}")

    # against the LLM extractor, if available
    llm_path = OUT / "extracted_features.jsonl"
    if llm_path.exists():
        llm = {json.loads(l)["custom_id"]: json.loads(l)["extracted"] for l in open(llm_path)}
        both = [(r["neg_score_0_10"], llm[r["custom_id"]]["sentiment_score"])
                for r in results if r["custom_id"] in llm]
        if len(both) > 2:
            d, l = zip(*both)
            print(f"corr(DistilBERT negativity, LLM sentiment): {np.corrcoef(d, l)[0,1]:.2f}")
        llm_sent = [llm[r["custom_id"]]["sentiment_score"] for r in results if r["custom_id"] in llm]
        sev2 = [gt[r["custom_id"]]["severity"] for r in results if r["custom_id"] in llm]
        print(f"corr(GT severity, LLM sentiment)        : {np.corrcoef(sev2, llm_sent)[0,1]:.2f}")


if __name__ == "__main__":
    main()
