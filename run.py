"""Run the triage pipeline over the emails and write predictions plus a run summary.

Example:
    python run.py --variant fewshot --model gpt-4.1-mini --out outputs/predictions_fewshot.json
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

from src.classify import classify_email, verify_duplicate
from src.dedupe import find_candidates
from src.llm import estimate_cost
from src.prompts import build_fewshot_block

DISPOSITIONS = ["tasks", "no_action", "duplicate", "human_review"]


def triage_one(email: dict, candidates: list, emails_by_id: dict, fewshot_block: str | None,
               model: str, use_cache: bool, stage2: bool) -> dict:
    """One non-exact email: Stage 2 checks its fuzzy candidates, else Stage 3 classifies it."""
    verify_metas, not_duplicate, verifier_errors = [], [], []
    if stage2:
        for cid, _score in candidates:                    # best score first; stop at first match
            verdict = verify_duplicate(email, emails_by_id[cid], model, use_cache)
            verify_metas.append(verdict["_meta"])
            if verdict["is_duplicate"]:
                return {"id": email["id"], "disposition": "duplicate", "categories": [],
                        "duplicate_of": cid, "duplicate_reason": verdict["reason"],
                        "_verify_metas": verify_metas}
            if verdict["error"]:
                verifier_errors.append(f"{cid}: {verdict['error']}")
            else:
                not_duplicate.append(cid)

    record = classify_email(email, fewshot_block, model, use_cache)
    if not stage2 and candidates:                         # similar earlier email, not verified
        record["possible_duplicate_of"] = [cid for cid, _score in candidates]
    if not_duplicate:
        record["verified_not_duplicate_of"] = not_duplicate
    if verifier_errors:
        record["verifier_error"] = verifier_errors
    if verify_metas:
        record["_verify_metas"] = verify_metas
    return record


def run_pipeline(emails: list[dict], variant: str, model: str, use_cache: bool, stage2: bool,
                 workers: int, fewshot_block: str | None) -> list[dict]:
    """Emails (in supplied order) -> one record per email, in the same order."""
    found = find_candidates(emails)                       # Stage 1: code only, no LLM
    emails_by_id = {e["id"]: e for e in emails}
    records: list[dict | None] = [None] * len(emails)
    to_triage = []
    for i, email in enumerate(emails):
        exact_of = found[email["id"]]["exact_of"]
        if exact_of:                                      # certain repeat -> no LLM call
            records[i] = {"id": email["id"], "disposition": "duplicate", "categories": [],
                          "duplicate_of": exact_of}
        else:
            to_triage.append(i)

    # Stages 2+3: LLM calls, several emails at once (I/O bound, so threads are fine).
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {i: pool.submit(triage_one, emails[i], found[emails[i]["id"]]["candidates"],
                                  emails_by_id, fewshot_block, model, use_cache, stage2)
                   for i in to_triage}
        for i, future in futures.items():
            try:
                records[i] = future.result()
            except Exception as e:                        # a bug or bad cache file must not lose the run
                records[i] = {"id": emails[i]["id"], "disposition": "human_review", "categories": [],
                              "error": f"pipeline: {type(e).__name__}: {e}"}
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
    verify_metas = [m for r in records for m in r.get("_verify_metas", [])]
    metas = [r["_meta"] for r in records if "_meta" in r] + verify_metas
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
        "verifier_calls": len(verify_metas),
        "verifier_errors": sum(len(r.get("verifier_error", [])) for r in records),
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


def summary_path_for(out_path: str) -> str:
    """outputs/predictions_X.json -> outputs/run_summary_X.json, so runs never overwrite each other."""
    folder = os.path.dirname(out_path) or "."
    stem = os.path.splitext(os.path.basename(out_path))[0].removeprefix("predictions_")
    return os.path.join(folder, f"run_summary_{stem}.json")


def load_fewshot_examples(split: dict, labels: list[dict]) -> list[dict]:
    """Label records to show the model as worked examples: tune ids only, never eval.

    Duplicate labels are skipped: the classifier cannot output "duplicate" (code decides it),
    so showing one would teach a label it is not allowed to give.
    """
    leaked = set(split["tune"]) & set(split["eval"])
    if leaked:
        raise ValueError(f"few-shot would leak eval ids: {sorted(leaked)}")
    by_id = {label["id"]: label for label in labels}
    return [by_id[i] for i in split["tune"] if by_id[i]["disposition"] != "duplicate"]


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
    parser.add_argument("--split", default="data/split.json", help="few-shot: tune/eval split")
    parser.add_argument("--labels", default="data/labelled_examples.json", help="few-shot: gold labels")
    args = parser.parse_args(argv)


    with open(args.emails, encoding="utf-8") as f:
        emails = json.load(f)
    if args.limit:
        emails = emails[:args.limit]

    fewshot_block = None
    if args.variant == "fewshot":
        with open(args.split, encoding="utf-8") as f:
            split = json.load(f)
        with open(args.labels, encoding="utf-8") as f:
            labels = json.load(f)
        examples = load_fewshot_examples(split, labels)
        with open(args.emails, encoding="utf-8") as f:   # full file: examples may sit past --limit
            emails_by_id = {e["id"]: e for e in json.load(f)}
        fewshot_block = build_fewshot_block(examples, emails_by_id)
        print(f"few-shot: {len(examples)} tune examples, {len(fewshot_block)} chars")

    start = time.perf_counter()
    records = run_pipeline(emails, args.variant, args.model, use_cache=not args.no_cache,
                           stage2=not args.no_stage2, workers=args.workers, fewshot_block=fewshot_block)
    summary = summarise(records, args.model, time.perf_counter() - start)
    summary["variant"] = args.variant
    summary["stage2"] = not args.no_stage2

    predictions = [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    summary_path = summary_path_for(args.out)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out} and {summary_path}")


if __name__ == "__main__":
    main()
