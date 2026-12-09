"""Standalone evaluator for supplier-email triage predictions.

Uses only the standard library and nothing from src/, so it can mark any
predictions file, whatever system produced it.

  python evaluate.py --pred P --gold G [--ids SPEC] [--emails E] [--out PREFIX]
  python evaluate.py --compare A B --gold G [--ids SPEC] [--out PREFIX]

SPEC is either "data/split.json:eval" (one key of a JSON object) or a path to
a JSON list of ids.
"""
import argparse
import json
import math
import os

DISPOSITIONS = {"tasks", "no_action", "duplicate", "human_review"}
CATEGORIES = ["contract_queries", "contracts", "special_offers", "stop_sales"]
EMPTY_CATEGORY_DISPOSITIONS = {"no_action", "duplicate"}   # categories must be []
ACTIONABLE = {"tasks", "human_review"}                      # a person must look at these
MISSING = "<missing>"     # no prediction for this id
INVALID = "<invalid>"     # a prediction whose disposition is not one of the 4
NOT_ROUTED = {"no_action", "duplicate", MISSING, INVALID}   # nobody will look at it


# ---------- loading ----------

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_ids(spec):
    """'data/split.json:eval' -> that key's list as a set; 'ids.json' -> the list as a set."""
    if spec is None:
        return None
    path, key = spec, None
    left, sep, right = spec.rpartition(":")
    if sep and left.endswith(".json"):        # so a Windows drive "C:" is not mistaken for a key
        path, key = left, right
    data = load_json(path)
    if isinstance(data, dict):
        if key is None:
            raise ValueError(f"{path} holds an object; name a key, e.g. {path}:eval")
        if key not in data:
            raise ValueError(f"{path} has no key {key!r} (keys: {', '.join(data)})")
        data = data[key]
    elif key is not None:
        raise ValueError(f"{path} holds a list, so ':{key}' makes no sense")
    return set(data)


# ---------- validation ----------

def is_record(p):
    return isinstance(p, dict) and isinstance(p.get("id"), str)


def has_valid_categories(p):
    cats = p.get("categories")
    if not isinstance(cats, list):
        return False
    if not all(isinstance(c, str) and c in CATEGORIES for c in cats):
        return False
    return len(set(cats)) == len(cats)        # the schema says categories is a set


def validate(preds, expected_ids, check_extra=True):
    """List every problem in a predictions file. Never raises on bad records.

    expected_ids: ids that must be predicted (None = don't check missing/extra).
    check_extra=False: only check missing, e.g. when expected_ids is just the
    gold ids and the file legitimately predicts other emails too.
    """
    seen = set()
    problems = {"duplicate_ids": [], "invalid_disposition": [], "invalid_category": [],
                "categories_on_empty": [], "error_records": []}
    malformed = 0
    for p in preds:
        if not is_record(p):
            malformed += 1
            continue
        pid = p["id"]
        if pid in seen:                        # only the first record per id is checked and scored
            if pid not in problems["duplicate_ids"]:
                problems["duplicate_ids"].append(pid)
            continue
        seen.add(pid)
        disposition = p.get("disposition")
        if not (isinstance(disposition, str) and disposition in DISPOSITIONS):
            problems["invalid_disposition"].append(pid)
        if disposition == "human_review" and "categories" not in p:
            pass                               # brief: optional for human_review
        elif not has_valid_categories(p):
            problems["invalid_category"].append(pid)
        elif disposition in EMPTY_CATEGORY_DISPOSITIONS and p["categories"]:
            problems["categories_on_empty"].append(pid)
        if p.get("error"):
            problems["error_records"].append(pid)

    result = {"missing": [], "extra": []}
    if expected_ids is not None:
        result["missing"] = sorted(expected_ids - seen)
        if check_extra:
            result["extra"] = sorted(seen - expected_ids)
    for key, ids in problems.items():
        result[key] = sorted(ids)
    result["malformed"] = malformed
    result["count"] = malformed + sum(len(v) for v in result.values() if isinstance(v, list))
    result["extra_checked"] = expected_ids is not None and check_extra
    return result


# ---------- scoring ----------

def first_by_id(preds):
    by_id = {}
    for p in preds:
        if is_record(p) and p["id"] not in by_id:
            by_id[p["id"]] = p
    return by_id


def predicted_disposition(p):
    if p is None:
        return MISSING
    d = p.get("disposition")
    return d if isinstance(d, str) and d in DISPOSITIONS else INVALID


def predicted_categories(p):
    cats = p.get("categories")
    return {c for c in cats if isinstance(c, str)} if isinstance(cats, list) else set()


def rate(num, den):
    return None if den == 0 else num / den


def prf(tp, fp, fn):
    """precision = of the ones we flagged, how many were right;
    recall = of the real ones, how many we flagged."""
    precision, recall = rate(tp, tp + fp), rate(tp, tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def in_scope(gold, ids):
    return [g for g in gold if ids is None or g["id"] in ids]


def score(preds, gold, ids):
    by_id = first_by_id(preds)
    scope = in_scope(gold, ids)
    confusion = {}
    correct = 0
    actionable_of, actionable_missed = 0, []
    flags = {label: [0, 0, 0] for label in ("duplicate", "human_review")}   # tp, fp, fn
    cat = {c: [0, 0, 0] for c in CATEGORIES}
    gold_tasks = both_tasks = exact = 0

    for g in scope:
        p = by_id.get(g["id"])
        gold_d, pred_d = g["disposition"], predicted_disposition(p)
        row = confusion.setdefault(gold_d, {})
        row[pred_d] = row.get(pred_d, 0) + 1
        correct += pred_d == gold_d

        if gold_d in ACTIONABLE:
            actionable_of += 1
            if pred_d in NOT_ROUTED:
                actionable_missed.append(g["id"])

        for label, counts in flags.items():
            if pred_d == label and gold_d == label:
                counts[0] += 1
            elif pred_d == label:
                counts[1] += 1
            elif gold_d == label:
                counts[2] += 1

        if gold_d == "tasks":                 # categories are scored only when both say tasks
            gold_tasks += 1
            if pred_d == "tasks":
                both_tasks += 1
                gold_cats, pred_cats = set(g["categories"]), predicted_categories(p)
                exact += gold_cats == pred_cats
                for c in CATEGORIES:
                    if c in gold_cats and c in pred_cats:
                        cat[c][0] += 1
                    elif c in pred_cats:
                        cat[c][1] += 1
                    elif c in gold_cats:
                        cat[c][2] += 1

    dup, hr = (prf(*flags[k]) for k in ("duplicate", "human_review"))
    for d in (dup, hr):
        del d["f1"]
    return {
        "n": len(scope),
        "disposition_correct": correct,
        "confusion": confusion,
        "actionable_missed": {"count": len(actionable_missed), "of": actionable_of,
                              "ids": sorted(actionable_missed)},
        "duplicate": dup,
        "human_review": hr,
        "categories": {
            "both_tasks_n": both_tasks,
            "exact_match": exact,
            "exact_over_all_gold_tasks": {"count": exact, "of": gold_tasks},
            "per_category": {c: prf(*cat[c]) for c in CATEGORIES},
        },
    }


# ---------- comparison ----------

def sign_test(b, c):
    """Exact two-sided sign test: if the two systems were equally good, how likely
    is a split of flips at least this lopsided?"""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def correct_ids(preds, gold, ids):
    by_id = first_by_id(preds)
    return {g["id"] for g in in_scope(gold, ids)
            if predicted_disposition(by_id.get(g["id"])) == g["disposition"]}


def compare(preds_a, preds_b, gold, ids):
    right_a, right_b = correct_ids(preds_a, gold, ids), correct_ids(preds_b, gold, ids)
    a_only, b_only = sorted(right_a - right_b), sorted(right_b - right_a)
    return {"a_right_b_wrong": a_only, "a_wrong_b_right": b_only,
            "p_value": sign_test(len(a_only), len(b_only))}


# ---------- markdown ----------

def fmt(count, of):
    return "n/a (0/0)" if of == 0 else f"{count}/{of} ({100 * count / of:.1f}%)"


def ratio_lines(name, m):
    return [f"- {name} precision: {fmt(m['tp'], m['tp'] + m['fp'])}",
            f"- {name} recall: {fmt(m['tp'], m['tp'] + m['fn'])}"]


def render_validation(v, title="Validation"):
    lines = [f"## {title}", "", f"- Total problems: {v['count']}"]
    if not v.get("extra_checked", True):
        lines.append("- extra ids: not checked (pass --emails data/emails.json to check)")
    for key in ("missing", "extra", "duplicate_ids", "invalid_disposition",
                "invalid_category", "categories_on_empty", "error_records"):
        if v[key]:
            lines.append(f"- {key}: {len(v[key])} ({', '.join(v[key])})")
    if v["malformed"]:
        lines.append(f"- malformed records (not an object with a string id): {v['malformed']}")
    return lines


def render_score(s, title):
    lines = [f"## {title}", "",
             f"- Disposition accuracy: {fmt(s['disposition_correct'], s['n'])}",
             f"- Actionable missed (gold tasks/human_review, predicted no_action/duplicate/"
             f"missing/invalid): {fmt(s['actionable_missed']['count'], s['actionable_missed']['of'])}"
             + (f" ({', '.join(s['actionable_missed']['ids'])})" if s['actionable_missed']['ids'] else "")]
    lines += ratio_lines("Duplicate", s["duplicate"])
    lines += ratio_lines("Human review", s["human_review"])

    preds_seen = sorted({p for row in s["confusion"].values() for p in row})
    lines += ["", "Confusion matrix (rows = gold, columns = predicted):", "",
              "| gold \\ pred | " + " | ".join(preds_seen) + " |",
              "|---" * (len(preds_seen) + 1) + "|"]
    for gold_d in sorted(s["confusion"]):
        row = s["confusion"][gold_d]
        lines.append(f"| {gold_d} | " + " | ".join(str(row.get(p, 0)) for p in preds_seen) + " |")

    c = s["categories"]
    lines += ["", "Categories (scored only where gold and prediction are both tasks):", "",
              f"- Exact set match: {fmt(c['exact_match'], c['both_tasks_n'])}",
              f"- Exact set match over all gold tasks: "
              f"{fmt(c['exact_over_all_gold_tasks']['count'], c['exact_over_all_gold_tasks']['of'])}",
              "", "| category | tp | fp | fn | precision | recall |", "|---|---|---|---|---|---|"]
    for name, m in c["per_category"].items():
        lines.append(f"| {name} | {m['tp']} | {m['fp']} | {m['fn']} | "
                     f"{fmt(m['tp'], m['tp'] + m['fp'])} | {fmt(m['tp'], m['tp'] + m['fn'])} |")
    return lines


def render_compare(r):
    a, b = r["a_right_b_wrong"], r["a_wrong_b_right"]
    return ["## A vs B (disposition, same ids)", "",
            f"- A right, B wrong: {len(a)}" + (f" ({', '.join(a)})" if a else ""),
            f"- A wrong, B right: {len(b)}" + (f" ({', '.join(b)})" if b else ""),
            f"- Sign test p-value (two-sided): {r['p_value']:.3f}"]


def render_markdown(report):
    lines = ["# Evaluation report", ""]
    for key in ("pred", "a", "b", "gold", "ids"):
        if report.get(key):
            lines.append(f"- {key}: `{report[key]}`")
    if "validation" in report:
        lines += [""] + render_validation(report["validation"])
    for side in ("a", "b"):
        if f"validation_{side}" in report:
            lines += [""] + render_validation(report[f"validation_{side}"], f"Validation: {side.upper()}")
    if "score" in report:
        lines += [""] + render_score(report["score"], "Scores")
    if "score_a" in report:
        lines += [""] + render_score(report["score_a"], "Scores: A")
        lines += [""] + render_score(report["score_b"], "Scores: B")
    if "compare" in report:
        lines += [""] + render_compare(report["compare"])
    return "\n".join(lines) + "\n"


# ---------- command line ----------

def load_predictions(parser, path):
    try:
        preds = load_json(path)
    except json.JSONDecodeError as e:
        parser.error(f"{path} is not valid JSON: {e}")
    if not isinstance(preds, list):
        parser.error(f"{path} must contain a JSON list of prediction records")
    return preds


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score triage predictions against gold labels.")
    parser.add_argument("--pred", help="predictions JSON file")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="two predictions files")
    parser.add_argument("--gold", required=True, help="gold labels JSON file")
    parser.add_argument("--ids", help='ids to score, e.g. "data/split.json:eval"')
    parser.add_argument("--emails", help="emails.json: every id in it must be predicted")
    parser.add_argument("--out", help="write PREFIX.md and PREFIX.json")
    args = parser.parse_args(argv)
    if bool(args.pred) == bool(args.compare):
        parser.error("give exactly one of --pred or --compare")

    gold = load_json(args.gold)
    try:
        ids = load_ids(args.ids)
    except ValueError as e:
        parser.error(str(e))
    if args.emails:                            # every email must be predicted, nothing else
        expected, check_extra = {e["id"] for e in load_json(args.emails)}, True
    else:                                      # at least every scored gold id must be predicted
        expected, check_extra = {g["id"] for g in in_scope(gold, ids)}, False
    report = {"gold": args.gold, "ids": args.ids}
    if args.pred:
        preds = load_predictions(parser, args.pred)
        report.update(pred=args.pred, validation=validate(preds, expected, check_extra),
                      score=score(preds, gold, ids))
    else:
        preds_a, preds_b = (load_predictions(parser, p) for p in args.compare)
        report.update(a=args.compare[0], b=args.compare[1],
                      validation_a=validate(preds_a, expected, check_extra),
                      validation_b=validate(preds_b, expected, check_extra),
                      score_a=score(preds_a, gold, ids), score_b=score(preds_b, gold, ids),
                      compare=compare(preds_a, preds_b, gold, ids))

    markdown = render_markdown(report)
    print(markdown)
    if args.out:
        folder = os.path.dirname(args.out)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(args.out + ".md", "w", encoding="utf-8") as f:
            f.write(markdown)
        with open(args.out + ".json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
