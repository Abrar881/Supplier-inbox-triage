"""Tests for the grouped tune/eval split (make_split.py)."""
from make_split import connected_groups, assign_split


def test_groups_are_transitive():
    # A~B and B~C -> A, B, C are one group even though A and C were never compared as similar.
    s = {("A", "B"): 0.9, ("B", "C"): 0.7}
    score = lambda x, y: s.get((x, y), s.get((y, x), 0.0))
    assert connected_groups(["A", "B", "C", "D"], score, 0.6) == [["A", "B", "C"], ["D"]]


def test_split_keeps_groups_whole_and_is_deterministic():
    groups = [["A", "B"], ["C"], ["D"], ["E", "F"]]
    labels = {i: {"disposition": d} for i, d in
              zip("ABCDEF", ["tasks", "duplicate", "no_action", "tasks", "human_review", "tasks"])}
    s1, s2 = assign_split(groups, labels, 42), assign_split(groups, labels, 42)
    assert s1 == s2                                    # same seed -> same split
    for g in groups:                                   # no group cut in half
        assert set(g) <= set(s1["tune"]) or set(g) <= set(s1["eval"])
    assert sorted(s1["tune"] + s1["eval"]) == list("ABCDEF")   # nothing lost or duplicated


def test_split_spreads_task_categories_not_just_dispositions():
    # All four are "tasks", so disposition-only balancing would ignore categories.
    # Each category appears twice -> both sides should get one of each.
    groups = [["A"], ["B"], ["C"], ["D"]]
    labels = {"A": {"disposition": "tasks", "categories": ["stop_sales"]},
              "B": {"disposition": "tasks", "categories": ["stop_sales"]},
              "C": {"disposition": "tasks", "categories": ["contracts"]},
              "D": {"disposition": "tasks", "categories": ["contracts"]}}
    for seed in range(10):
        s = assign_split(groups, labels, seed)
        for side in ("tune", "eval"):
            cats = {c for i in s[side] for c in labels[i]["categories"]}
            assert cats == {"stop_sales", "contracts"}, (seed, s)


def test_committed_split_has_no_near_copies_across_sides():
    # Leakage guard on the REAL committed split: no tune email may be a near-copy of an
    # eval email, or few-shot examples (from tune) would leak eval content.
    import json
    from make_split import SPLIT_THRESHOLD
    from src.dedupe import similarity
    from src.normalise import tokens
    emails = {e["id"]: e for e in json.load(open("data/emails.json", encoding="utf-8"))}
    split = json.load(open("data/split.json", encoding="utf-8"))
    worst = max((similarity(tokens(emails[a]), tokens(emails[b])), a, b)
                for a in split["tune"] for b in split["eval"])
    assert worst[0] < SPLIT_THRESHOLD, worst
