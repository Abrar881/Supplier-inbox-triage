"""Split the 40 labelled examples into a tune set and an eval set.

Why groups: if a duplicate sits in eval but its original sits in tune, the
few-shot prompt (built from tune) could contain the near-identical text of an
eval email -> the eval score would be inflated (leakage). So we first group
emails that are similar (>= threshold, transitively), then assign WHOLE
groups to one side.

Run:  python make_split.py      -> writes data/split.json
"""
import json
import random
from collections import Counter
from typing import Callable

from src.dedupe import similarity
from src.normalise import tokens

SEED = 42
# Leakage threshold, deliberately separate from dedupe.T_LOW (the duplicate threshold):
# - lower than T_LOW, because a shared TEMPLATE (e.g. the "Su Factura" invoices, C011 at
#   0.58 to C037) leaks into few-shot examples even when it isn't a duplicate;
# - its own constant, so changing T_LOW later can't silently change the eval set.
# On this data 0.45/0.5/0.55 give the same groups; the largest tune-eval similarity is 0.16.
SPLIT_THRESHOLD = 0.5


def connected_groups(ids: list[str], score: Callable[[str, str], float],
                     threshold: float) -> list[list[str]]:
    """Group ids so any two linked by a chain of pairs with score >= threshold share a group.

    Uses union-find: every id starts as its own group; each similar pair merges two groups.
    """
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for a_idx, a in enumerate(ids):
        for b in ids[a_idx + 1:]:
            if score(a, b) >= threshold:
                parent[find(a)] = find(b)          # merge the two groups

    groups = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def tags(label: dict) -> set[str]:
    """What we want both sides to cover: the disposition, plus categories for tasks.

    Categories only count for tasks because that is the only place they are scored.
    """
    result = {label["disposition"]}
    if label["disposition"] == "tasks":
        result |= set(label.get("categories") or [])
    return result


def assign_split(groups: list[list[str]], labels: dict[str, dict], seed: int = SEED) -> dict:
    """Put each whole group on one side, trying to give BOTH sides every tag.

    Greedy rule per group (in a seeded random order):
      1. eval is missing one of this group's tags -> eval
      2. else tune is missing one                 -> tune
      3. else whichever side currently has fewer emails
    """
    order = list(groups)
    random.Random(seed).shuffle(order)
    sides = {"tune": [], "eval": []}
    for group in order:
        group_tags = set().union(*(tags(labels[i]) for i in group))
        seen = {name: set().union(*(tags(labels[i]) for i in ids)) for name, ids in sides.items()}
        if group_tags - seen["eval"]:
            side = "eval"
        elif group_tags - seen["tune"]:
            side = "tune"
        else:
            side = min(sides, key=lambda name: len(sides[name]))   # ties -> "tune" (first key)
        sides[side].extend(group)
    return {name: sorted(ids) for name, ids in sides.items()}


def main():
    with open("data/emails.json", encoding="utf-8") as f:
        emails = {e["id"]: e for e in json.load(f)}
    with open("data/labelled_examples.json", encoding="utf-8") as f:
        labels = {x["id"]: x for x in json.load(f)}

    ids = sorted(labels)
    toks = {i: tokens(emails[i]) for i in ids}
    groups = connected_groups(ids, lambda a, b: similarity(toks[a], toks[b]), SPLIT_THRESHOLD)
    split = assign_split(groups, labels, SEED)

    with open("data/split.json", "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "threshold": SPLIT_THRESHOLD, "tune": split["tune"],
                   "eval": split["eval"], "groups": groups}, f, indent=2)

    print(f"{len(groups)} groups; multi-email groups: {[g for g in groups if len(g) > 1]}")
    for name in ("tune", "eval"):
        counts = Counter(labels[i]["disposition"] for i in split[name])
        print(f"{name}: {len(split[name])} emails  {dict(sorted(counts.items()))}")
    print("wrote data/split.json")


if __name__ == "__main__":
    main()
