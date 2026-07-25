"""Synthetic transcript generation CLI.

Dry-run by default — NO API calls, no cost. Prints sample prompts and a cost
estimate per model. Live mode uses the Batch API (50% discount).

Usage:
  python -m src.generation.generate --n 20                 # dry-run, 20 customers
  python -m src.generation.generate --n 2000 --live --model claude-haiku-4-5
  python -m src.generation.generate --check BATCH_ID       # poll + collect results
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .prompts import SYSTEM, build_prompt, style_exemplar
from .scenario import build_scenario, sample_customers

DATA = Path("data")
OUT = DATA / "synthetic"

# $/MTok (input, output) — Claude API list prices, 2026-07
PRICES = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-5": (2.00, 10.00),  # intro pricing through 2026-08-31
    "claude-opus-4-8": (5.00, 25.00),
}
EST_OUTPUT_TOKENS = 650  # ~20-turn transcript
MAX_TOKENS = 1500


def prepare(n: int, seed: int) -> list[dict]:
    df = pd.read_csv(DATA / "raw/cell2cell/cell2celltrain.csv")
    talkmap = pd.read_csv(DATA / "raw/talkmap/talkmap_sample_10k.csv")
    customers = sample_customers(df, n, seed=seed)
    jobs = []
    for i, (_, row) in enumerate(customers.iterrows()):
        scenario = build_scenario(row)
        prompt = build_prompt(scenario, style_exemplar(talkmap, i))
        jobs.append({"scenario": scenario, "prompt": prompt})
    return jobs


def est_tokens(text: str) -> int:
    return len(text) // 4  # rough; real counts via count_tokens need an API key


def dry_run(jobs: list[dict]) -> None:
    in_tok = sum(est_tokens(SYSTEM + j["prompt"]) for j in jobs)
    out_tok = EST_OUTPUT_TOKENS * len(jobs)
    print(f"jobs: {len(jobs)} | est input tokens: {in_tok:,} | est output: {out_tok:,}\n")
    print(f"{'model':<22}{'direct':>10}{'batch (50%)':>14}")
    for m, (pi, po) in PRICES.items():
        cost = (in_tok * pi + out_tok * po) / 1e6
        print(f"{m:<22}{'$%.2f' % cost:>10}{'$%.2f' % (cost / 2):>14}")
    churn = sum(j["scenario"]["churn"] for j in jobs)
    doms = pd.Series([d for j in jobs for d in j["scenario"]["domains"]]).value_counts()
    print(f"\nchurners: {churn}/{len(jobs)} | domain mix:\n{doms.to_string()}")
    print("\n=== SAMPLE PROMPT (job 0) ===\n")
    print(f"[system]\n{SYSTEM}\n\n[user]\n{jobs[0]['prompt']}")


def run_pilot(jobs: list[dict], model: str) -> None:
    """Small synchronous run for quality review — direct API, immediate results."""
    import anthropic

    client = anthropic.Anthropic()
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"pilot_{model.replace('claude-', '').replace('-', '_')}.jsonl"
    total_in = total_out = 0
    with open(out_path, "w") as f:
        for i, j in enumerate(jobs):
            resp = client.messages.create(
                model=model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM,
                messages=[{"role": "user", "content": j["prompt"]}],
            )
            text = next((b.text for b in resp.content if b.type == "text"), "")
            total_in += resp.usage.input_tokens
            total_out += resp.usage.output_tokens
            f.write(json.dumps({"custom_id": f"cust-{j['scenario']['customer_id']}",
                                "scenario": j["scenario"],
                                "transcript": text}) + "\n")
            print(f"  {i+1}/{len(jobs)} cust-{j['scenario']['customer_id']} "
                  f"({resp.usage.output_tokens} out tok)")
    pi, po = PRICES[model]
    cost = (total_in * pi + total_out * po) / 1e6
    print(f"\nsaved -> {out_path}")
    print(f"tokens: {total_in:,} in / {total_out:,} out | actual cost: ${cost:.3f}")


def submit_batch(jobs: list[dict], model: str) -> None:
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "ground_truth.jsonl", "w") as f:
        for j in jobs:
            f.write(json.dumps({"custom_id": f"cust-{j['scenario']['customer_id']}",
                                **j["scenario"]}) + "\n")

    client = anthropic.Anthropic()
    requests = [
        Request(
            custom_id=f"cust-{j['scenario']['customer_id']}",
            params=MessageCreateParamsNonStreaming(
                model=model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM,
                messages=[{"role": "user", "content": j["prompt"]}],
            ),
        )
        for j in jobs
    ]
    batch = client.messages.batches.create(requests=requests)
    (OUT / "batch_id.txt").write_text(batch.id)
    print(f"submitted batch {batch.id} ({len(requests)} requests, model={model})")
    print("poll with: python -m src.generation.generate --check", batch.id)


def check_batch(batch_id: str) -> None:
    import anthropic

    client = anthropic.Anthropic()
    batch = client.messages.batches.retrieve(batch_id)
    print(f"status: {batch.processing_status} | counts: {batch.request_counts}")
    if batch.processing_status != "ended":
        return
    n_ok = n_err = 0
    with open(OUT / "transcripts.jsonl", "w") as f:
        for result in client.messages.batches.results(batch_id):
            if result.result.type == "succeeded":
                msg = result.result.message
                text = next((b.text for b in msg.content if b.type == "text"), "")
                f.write(json.dumps({"custom_id": result.custom_id,
                                    "transcript": text,
                                    "usage": msg.usage.to_dict()}) + "\n")
                n_ok += 1
            else:
                n_err += 1
                print(f"  {result.custom_id}: {result.result.type}", file=sys.stderr)
    print(f"saved {n_ok} transcripts -> {OUT/'transcripts.jsonl'} ({n_err} errors)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="claude-haiku-4-5", choices=list(PRICES))
    ap.add_argument("--live", action="store_true", help="actually submit the batch")
    ap.add_argument("--pilot", action="store_true",
                    help="small synchronous run via direct API (quality review)")
    ap.add_argument("--check", metavar="BATCH_ID", help="poll a batch / collect results")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    if args.check:
        check_batch(args.check)
        return
    jobs = prepare(args.n, args.seed)
    if args.pilot:
        run_pilot(jobs, args.model)
    elif args.live:
        submit_batch(jobs, args.model)
    else:
        dry_run(jobs)


if __name__ == "__main__":
    main()
