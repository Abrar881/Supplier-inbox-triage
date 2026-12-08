"""Tests for Stage 1 duplicate candidate finding (src/dedupe.py)."""
from src.dedupe import jaccard, similarity, find_candidates


def E(id, body):
    """Build a minimal fake email with no attachments."""
    return {"id": id, "body": body, "attachments": []}


def test_jaccard_empty_sets():
    # Two empty emails share nothing meaningful: 0.0, not a divide-by-zero crash.
    assert jaccard(set(), set()) == 0.0


def test_similarity_identical_and_disjoint():
    assert similarity(["a", "b"], ["a", "b"]) == 1.0
    assert similarity(["a"], ["z"]) == 0.0


def test_exact_repeat_points_to_earliest():
    # C3 is C1 with different capitalisation -> exact after normalising.
    r = find_candidates([E("C1", "close sales 1-5 may"), E("C2", "other"), E("C3", "Close sales 1-5 MAY")])
    assert r["C3"]["exact_of"] == "C1" and r["C3"]["candidates"] == []
    assert r["C1"]["exact_of"] is None


def test_near_repeat_is_candidate_not_exact():
    # Same long text, different booking number -> very similar but NOT exact.
    base = " ".join(f"word{i}" for i in range(60))
    r = find_candidates([E("C1", base + " booking 111"), E("C2", base + " booking 222")])
    assert r["C2"]["exact_of"] is None
    assert r["C2"]["candidates"][0][0] == "C1" and r["C2"]["candidates"][0][1] >= 0.9


def test_only_earlier_emails_considered():
    # The FIRST copy is the original; only the later one can be a duplicate.
    r = find_candidates([E("C1", "x y z"), E("C2", "x y z")])
    assert r["C1"]["exact_of"] is None


def test_exact_of_is_the_earliest_of_several_copies():
    # Three copies: the third must point to the FIRST, not the second.
    r = find_candidates([E("C1", "same text here"), E("C2", "same text here"), E("C3", "same text here")])
    assert r["C2"]["exact_of"] == "C1"
    assert r["C3"]["exact_of"] == "C1"


def test_same_body_different_subject_is_not_exact():
    # Brief: a duplicate repeats the same content. A stop vs a reopen with an identical
    # body must go to the verifier, never be auto-suppressed.
    a = {"id": "C1", "subject": "STOP SALES Hotel X", "body": "see attached dates", "attachments": []}
    b = {"id": "C2", "subject": "RE-OPEN Hotel X", "body": "see attached dates", "attachments": []}
    r = find_candidates([a, b])
    assert r["C2"]["exact_of"] is None
    assert r["C2"]["candidates"] and r["C2"]["candidates"][0][0] == "C1"


def test_reply_prefix_alone_does_not_block_exact():
    a = {"id": "C1", "subject": "Stop sales Hotel X", "body": "close 1-5 may", "attachments": []}
    b = {"id": "C2", "subject": "Fwd: Stop sales Hotel X", "body": "close 1-5 may", "attachments": []}
    assert find_candidates([a, b])["C2"]["exact_of"] == "C1"


def test_candidates_sorted_desc_and_capped_at_top_k():
    # 4 earlier near-copies with decreasing overlap; the 5th email should get the best 3, best first.
    base = [f"w{i}" for i in range(100)]
    emails = [E(f"C{k}", " ".join(base[:100 - 5 * k] + [f"x{k}{j}" for j in range(5 * k)])) for k in range(1, 5)]
    emails.append(E("C9", " ".join(base)))
    cands = find_candidates(emails, top_k=3)["C9"]["candidates"]
    assert [c[0] for c in cands] == ["C1", "C2", "C3"]
    assert cands[0][1] > cands[1][1] > cands[2][1]
