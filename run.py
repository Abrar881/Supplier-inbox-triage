"""Run the triage pipeline over the emails and write predictions plus a run summary.

Example:
    python run.py --variant baseline --model gpt-4.1-mini --out outputs/predictions_baseline.json --no-stage2
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

from src.classify import classify_email
from src.dedupe import find_candidates
from src.llm import estimate_cost

DISPOSITIONS = ["tasks", "no_action", "duplicate", "human_review"]


def run_pipeline(emails: list[dict], variant: str, model: str, use_cache: bool, stage2: bool,
                 workers: int, fewshot_block: str | None) -> list[dict]:
    """Emails (in supplied order) -> one record per email, in the same order."""
    if stage2:
        raise NotImplementedError("Stage 2 duplicate verifier arrives in Task 7; use --no-stage2")

    found = find_candidates(emails)                       # Stage 1: code only, no LLM
    records: list[dict | None] = [None] * len(emails)
    to_classify = []
    for i, email in enumerate(emails):
        exact_of = found[email["id"]]["exact_of"]
        if exact_of:                                      # certain repeat -> no LLM call
            records[i] = {"id": email["id"], "disposition": "duplicate", "categories": [],
                          "duplicate_of": exact_of}
        else:
            to_classify.append(i)

    # Stage 3: LLM classification, several calls at once (I/O bound, so threads are fine).
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {i: pool.submit(classify_email, emails[i], fewshot_block, model, use_cache)
                   for i in to_classify}
        for i, future in futures.items():
            record = future.result()
            hints = [cid for cid, _score in found[emails[i]["id"]]["candidates"]]
            if hints:                                     # similar earlier email, not yet verified
                record["possible_duplicate_of"] = hints
            records[i] = record
    return records


def _p95(values: list[float]) -> float | None:
    """95th percentile by nearest rank; None when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _usage_block(metas: list[dict]) -> dict:
    latencies = [m["latency_s"] for m in metas]
    return {"calls": len(metas),
            "input_tokens": sum(m["usage"]["input_tokens"] for m in metas),
            "output_tokens": sum(m["usage"]["output_tokens"] for m in metas),
            "latency_total_s": round(sum(latencies), 3),
            "latency_mean_s": sum(latencies) / len(latencies) if latencies else None,
            "latency_p95_s": _p95(latencies)}


def summarise(records: list[dict], model: str, wall_s: float) -> dict:
    """Counts, errors, tokens, latency and an ESTIMATED cost for one run.

    Cached calls replay the usage and latency stored from the original live call. They are
    reported separately ("replayed") so a replay never looks like money or time spent now.
    """
    metas = [r["_meta"] for r in records if "_meta" in r]
    live = [m for m in metas if not m["cached"]]
    replayed = [m for m in metas if m["cached"]]
    live_block, replayed_block = _usage_block(live), _usage_block(replayed)
    total_in = live_block["input_tokens"] + replayed_block["input_tokens"]
    total_out = live_block["output_tokens"] + replayed_block["output_tokens"]

    return {
        "model": model,
        "n_records": len(records),
        "counts": {d: sum(r["disposition"] == d for r in records) for d in DISPOSITIONS},
        "errors": sum("error" in r for r in records),
        "truncated": sum(bool(r.get("truncated")) for r in records),
        "llm_calls": len(metas),
        "live_calls": len(live),
        "cached_calls": len(replayed),
        "live": live_block,
        "replayed": {**replayed_block,
                     "note": "usage/latency stored from the original live run, not spent in this run"},
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "estimated_cost_usd_this_run": estimate_cost(model, live_block["input_tokens"], live_block["output_tokens"]),
        "estimated_cost_usd_full_fresh_run": estimate_cost(model, total_in, total_out),
        "cost_note": "ESTIMATE: tokens x list price in src/llm.py PRICES (None if model not priced)",
        "wall_clock_s": round(wall_s, 3),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Supplier email triage")
    parser.add_argument("--variant", choices=["baseline", "fewshot"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, help="predictions JSON path")
    parser.add_argument("--emails", default="data/emails.json")
    parser.add_argument("--no-cache", action="store_true", help="always call the API")
    parser.add_argument("--no-stage2", action="store_true", help="skip the LLM duplicate verifier")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="only the first N emails (smoke runs)")
    args = parser.parse_args(argv)

    if args.variant == "fewshot":
        parser.error("the fewshot variant arrives in Task 6")
    if not args.no_stage2:
        parser.error("Stage 2 arrives in Task 7; pass --no-stage2")

    with open(args.emails, encoding="utf-8") as f:
        emails = json.load(f)
    if args.limit:
        emails = emails[:args.limit]

    start = time.perf_counter()
    records = run_pipeline(emails, args.variant, args.model, use_cache=not args.no_cache,
                           stage2=not args.no_stage2, workers=args.workers, fewshot_block=None)
    summary = summarise(records, args.model, time.perf_counter() - start)
    summary["variant"] = args.variant

    predictions = [{k: v for k, v in r.items() if k != "_meta"} for r in records]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    summary_path = os.path.join(os.path.dirname(args.out) or ".", f"run_summary_{args.variant}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out} and {summary_path}")


if __name__ == "__main__":
    main()
