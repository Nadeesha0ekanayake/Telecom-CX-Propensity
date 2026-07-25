"""LLM feature extraction over synthetic transcripts (Phase 2b).

Dry-run by default. Pilot mode extracts a sample and scores it against ground
truth immediately. Live mode runs the full set via the Batch API.

Usage:
  python -m src.extraction.extract --n 50                    # dry-run estimate
  python -m src.extraction.extract --n 50 --pilot --model claude-haiku-4-5
  python -m src.extraction.extract --live --model claude-haiku-4-5   # all 2000
  python -m src.extraction.extract --check BATCH_ID
"""

import argparse
import json
from pathlib import Path

from .schema import EXTRACTION_SCHEMA, EXTRACTION_SYSTEM, extraction_prompt

OUT = Path("data/processed")
SYN = Path("data/synthetic")

PRICES = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-opus-4-8": (5.00, 25.00),
}
EST_OUTPUT_TOKENS = 120  # small JSON object
MAX_TOKENS = 500

OUTPUT_CONFIG = {"format": {"type": "json_schema", "schema": EXTRACTION_SCHEMA}}


def load_jobs(n: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in open(SYN / "transcripts.jsonl")]
    gt = {json.loads(l)["custom_id"]: json.loads(l) for l in open(SYN / "ground_truth.jsonl")}
    jobs = [{"custom_id": r["custom_id"], "transcript": r["transcript"],
             "gt": gt[r["custom_id"]]} for r in rows]
    return jobs[:n] if n else jobs


def dry_run(jobs: list[dict]) -> None:
    in_tok = sum(len(EXTRACTION_SYSTEM + extraction_prompt(j["transcript"])) for j in jobs) // 4
    out_tok = EST_OUTPUT_TOKENS * len(jobs)
    print(f"jobs: {len(jobs)} | est input tokens: {in_tok:,} | est output: {out_tok:,}")
    print("(input estimate is chars/4 — Sonnet/Opus tokenizers count ~30% higher)\n")
    print(f"{'model':<22}{'direct':>10}{'batch (50%)':>14}")
    for m, (pi, po) in PRICES.items():
        cost = (in_tok * pi + out_tok * po) / 1e6
        print(f"{m:<22}{'$%.2f' % cost:>10}{'$%.2f' % (cost / 2):>14}")


def score(results: list[dict]) -> None:
    """Compare extraction output with generation ground truth."""
    n = ok_dom = ok_fru = ok_rep = ok_unr = ok_leave = 0
    sent_by_sev = []
    for r in results:
        gt, ex = r["gt"], r["extracted"]
        if gt.get("brief_violation"):
            continue
        n += 1
        ok_dom += ex["primary_issue_domain"] in gt["domains"]
        ok_fru += ex["frustration_trend"] == gt["frustration_trend"]
        ok_rep += ex["repeat_contact"] == gt["repeat_contact"]
        ok_unr += ex["unresolved"] == gt["unresolved"]
        ok_leave += ex["leave_intent"] == gt.get("voiced_leave_intent", False)
        sent_by_sev.append((gt["severity"], ex["sentiment_score"]))
    print(f"\n=== extraction accuracy vs ground truth (n={n}, violations excluded) ===")
    print(f"primary domain in GT domains: {ok_dom/n:.1%}")
    print(f"frustration trend exact:      {ok_fru/n:.1%}")
    print(f"repeat contact:               {ok_rep/n:.1%}")
    print(f"unresolved:                   {ok_unr/n:.1%}")
    print(f"leave intent:                 {ok_leave/n:.1%}")
    if len(sent_by_sev) > 2:
        import numpy as np
        sev, sen = zip(*sent_by_sev)
        print(f"corr(GT severity, extracted sentiment): {np.corrcoef(sev, sen)[0,1]:.2f}")


def run_pilot(jobs: list[dict], model: str) -> None:
    import anthropic

    client = anthropic.Anthropic()
    OUT.mkdir(parents=True, exist_ok=True)
    results, total_in, total_out = [], 0, 0
    for i, j in enumerate(jobs):
        resp = client.messages.create(
            model=model, max_tokens=MAX_TOKENS, system=EXTRACTION_SYSTEM,
            output_config=OUTPUT_CONFIG,
            messages=[{"role": "user", "content": extraction_prompt(j["transcript"])}],
        )
        text = next(b.text for b in resp.content if b.type == "text")
        results.append({**j, "extracted": json.loads(text)})
        total_in += resp.usage.input_tokens
        total_out += resp.usage.output_tokens
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(jobs)}")
    suffix = model.replace("claude-", "").replace("-", "_")
    path = OUT / f"extraction_pilot_{suffix}.jsonl"
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps({"custom_id": r["custom_id"], "extracted": r["extracted"]}) + "\n")
    pi, po = PRICES[model]
    print(f"saved -> {path}")
    print(f"tokens: {total_in:,} in / {total_out:,} out | actual cost: ${(total_in*pi+total_out*po)/1e6:.3f}")
    score(results)


def submit_batch(jobs: list[dict], model: str) -> None:
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    requests = [
        Request(
            custom_id=j["custom_id"],
            params=MessageCreateParamsNonStreaming(
                model=model, max_tokens=MAX_TOKENS, system=EXTRACTION_SYSTEM,
                output_config=OUTPUT_CONFIG,
                messages=[{"role": "user", "content": extraction_prompt(j["transcript"])}],
            ),
        )
        for j in jobs
    ]
    batch = client.messages.batches.create(requests=requests)
    (SYN / "extraction_batch_id.txt").write_text(batch.id + "\n")
    print(f"submitted batch {batch.id} ({len(requests)} requests, model={model})")


def check_batch(batch_id: str) -> None:
    import anthropic

    client = anthropic.Anthropic()
    batch = client.messages.batches.retrieve(batch_id)
    print(f"status: {batch.processing_status} | counts: {batch.request_counts}")
    if batch.processing_status != "ended":
        return
    gt = {json.loads(l)["custom_id"]: json.loads(l) for l in open(SYN / "ground_truth.jsonl")}
    results, n_err = [], 0
    with open(OUT / "extracted_features.jsonl", "w") as f:
        for result in client.messages.batches.results(batch_id):
            if result.result.type == "succeeded":
                msg = result.result.message
                text = next(b.text for b in msg.content if b.type == "text")
                ex = json.loads(text)
                f.write(json.dumps({"custom_id": result.custom_id, "extracted": ex}) + "\n")
                results.append({"custom_id": result.custom_id, "gt": gt[result.custom_id],
                                "extracted": ex})
            else:
                n_err += 1
    print(f"saved {len(results)} -> {OUT/'extracted_features.jsonl'} ({n_err} errors)")
    score(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--model", default="claude-haiku-4-5", choices=list(PRICES))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--check", metavar="BATCH_ID")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    if args.check:
        check_batch(args.check)
        return
    jobs = load_jobs(args.n)
    if args.pilot:
        run_pilot(jobs, args.model)
    elif args.live:
        submit_batch(jobs, args.model)
    else:
        dry_run(jobs)


if __name__ == "__main__":
    main()
