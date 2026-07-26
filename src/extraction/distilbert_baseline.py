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


def customer_utterances(transcript: str) -> list[str]:
    return [
        l.split(":", 1)[1].strip()
        for l in transcript.splitlines()
        if re.match(r"^customer:", l, re.I)
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--whole-call", action="store_true",
                    help="score one concatenated blob per call (weaker: corr 0.22 vs 0.35)")
    args = ap.parse_args()

    from transformers import pipeline

    rows = [json.loads(l) for l in open(SYN / "transcripts.jsonl")]
    gt = {json.loads(l)["custom_id"]: json.loads(l) for l in open(SYN / "ground_truth.jsonl")}
    if args.n:
        rows = rows[: args.n]

    clf = pipeline("sentiment-analysis", model=MODEL, truncation=True,
                   max_length=256, batch_size=64)

    def neg_of(pred: dict) -> float:
        return pred["score"] if pred["label"] == "NEGATIVE" else 1 - pred["score"]

    t0 = time.time()
    results = []
    if args.whole_call:
        for r in rows:
            pred = clf(" ".join(customer_utterances(r["transcript"])))[0]
            results.append({"custom_id": r["custom_id"],
                            "neg_mean": round(neg_of(pred) * 10, 2),
                            "neg_last_third": round(neg_of(pred) * 10, 2)})
    else:
        # per-utterance scoring (default) — the method behind the reported numbers:
        # score every customer utterance, aggregate mean + last-third mean
        all_utts, spans = [], []
        for r in rows:
            utts = customer_utterances(r["transcript"])
            spans.append((r["custom_id"], len(all_utts), len(all_utts) + len(utts)))
            all_utts.extend(utts)
        neg = np.array([neg_of(p) for p in clf(all_utts)])
        for cid, a, b in spans:
            seg = neg[a:b]
            last3 = seg[int(len(seg) * 2 / 3):] if len(seg) >= 3 else seg
            results.append({"custom_id": cid,
                            "neg_mean": round(float(seg.mean() * 10), 2),
                            "neg_last_third": round(float(last3.mean() * 10), 2)})
    elapsed = time.time() - t0

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "distilbert_sentiment.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # correlation with GT severity
    sev = [gt[r["custom_id"]]["severity"] for r in results]
    neg = [r["neg_mean"] for r in results]
    print(f"n={len(results)} | {elapsed:.1f}s total ({elapsed/len(results)*1000:.0f} ms/call) | cost: $0")
    print(f"corr(GT severity, DistilBERT negativity): {np.corrcoef(sev, neg)[0,1]:.2f}")

    # against the LLM extractor, if available
    llm_path = OUT / "extracted_features.jsonl"
    if llm_path.exists():
        llm = {json.loads(l)["custom_id"]: json.loads(l)["extracted"] for l in open(llm_path)}
        both = [(r["neg_mean"], llm[r["custom_id"]]["sentiment_score"])
                for r in results if r["custom_id"] in llm]
        if len(both) > 2:
            d, l = zip(*both)
            print(f"corr(DistilBERT negativity, LLM sentiment): {np.corrcoef(d, l)[0,1]:.2f}")
        llm_sent = [llm[r["custom_id"]]["sentiment_score"] for r in results if r["custom_id"] in llm]
        sev2 = [gt[r["custom_id"]]["severity"] for r in results if r["custom_id"] in llm]
        print(f"corr(GT severity, LLM sentiment)        : {np.corrcoef(sev2, llm_sent)[0,1]:.2f}")


if __name__ == "__main__":
    main()
