import pytest

import run


def mail(i, body, subject="S"):
    return {"id": i, "subject": subject, "from": "f", "date": "d", "body": body, "attachments": []}


BODY = "please close room a for the dates one to five of may thank you kindly"


def fake_classify(calls):
    def f(email, fewshot_block, model, use_cache=True, client=None):
        calls.append(email["id"])
        return {"id": email["id"], "disposition": "tasks", "categories": ["stop_sales"],
                "_meta": {"usage": {"input_tokens": 10, "output_tokens": 2}, "latency_s": 1.0, "cached": False}}
    return f


def test_pipeline_order_exact_duplicates_and_fuzzy_hints(monkeypatch):
    calls = []
    monkeypatch.setattr(run, "classify_email", fake_classify(calls))
    emails = [mail("C1", BODY), mail("C2", "totally different words about an invoice payment"),
              mail("C3", BODY),                       # exact repeat of C1
              mail("C4", BODY, subject="Other")]      # same body, new subject -> only a candidate
    recs = run.run_pipeline(emails, "baseline", "m", use_cache=True, stage2=False, workers=2, fewshot_block=None)
    assert [r["id"] for r in recs] == ["C1", "C2", "C3", "C4"]
    assert recs[2] == {"id": "C3", "disposition": "duplicate", "categories": [], "duplicate_of": "C1"}
    assert "C3" not in calls                          # no LLM call for a certain duplicate
    assert recs[3]["possible_duplicate_of"] == ["C1", "C3"]   # C3 is a copy of C1, so it matches too
    assert sorted(calls) == ["C1", "C2", "C4"]


VMETA = {"usage": {"input_tokens": 7, "output_tokens": 1}, "latency_s": 0.5, "cached": False}


def stage2_setup(monkeypatch, verdicts):
    """C2 has two fuzzy candidates (C1 scored higher). verdicts: earlier id -> verify result."""
    calls, verified = [], []
    monkeypatch.setattr(run, "classify_email", fake_classify(calls))
    monkeypatch.setattr(run, "find_candidates", lambda emails: {
        "C0": {"exact_of": None, "candidates": []},
        "C1": {"exact_of": None, "candidates": []},
        "C2": {"exact_of": None, "candidates": [("C1", 0.9), ("C0", 0.7)]}})

    def fake_verify(new, old, model, use_cache=True, client=None):
        verified.append((new["id"], old["id"]))
        return {**verdicts[old["id"]], "_meta": VMETA}
    monkeypatch.setattr(run, "verify_duplicate", fake_verify)
    emails = [mail("C0", "a"), mail("C1", "b"), mail("C2", "c")]
    recs = run.run_pipeline(emails, "baseline", "m", True, stage2=True, workers=2, fewshot_block=None)
    return recs, calls, verified


NO = {"is_duplicate": False, "reason": "different booking", "differences": ["ref"], "error": None}
YES = {"is_duplicate": True, "reason": "same invoice", "differences": [], "error": None}


def test_pipeline_stage2_marks_verified_duplicate(monkeypatch):
    recs, calls, verified = stage2_setup(monkeypatch, {"C1": YES, "C0": NO})
    r = recs[2]
    assert r["disposition"] == "duplicate" and r["categories"] == [] and r["duplicate_of"] == "C1"
    assert r["duplicate_reason"] == "same invoice"
    assert verified == [("C2", "C1")]                  # stops at the first match, best score first
    assert "C2" not in calls                           # no classification for a verified duplicate


def test_pipeline_stage2_not_duplicate_is_classified(monkeypatch):
    err = {**NO, "error": "timeout"}
    recs, calls, verified = stage2_setup(monkeypatch, {"C1": NO, "C0": err})
    r = recs[2]
    assert r["disposition"] == "tasks" and "C2" in calls
    assert verified == [("C2", "C1"), ("C2", "C0")]
    assert r["verified_not_duplicate_of"] == ["C1"]    # C0 errored: not verified either way
    assert r["verifier_error"] == ["C0: timeout"]
    assert "possible_duplicate_of" not in r            # hint replaced by a verified answer


def test_summary_counts_verifier_calls(monkeypatch):
    recs, _, _ = stage2_setup(monkeypatch, {"C1": NO, "C0": NO})
    s = run.summarise(recs, "m", wall_s=1.0)
    assert s["llm_calls"] == 3 + 2                     # 3 classifications + 2 verifications
    assert s["verifier_calls"] == 2 and s["verifier_errors"] == 0


def rec(disp, cached=None, inp=0, out=0, lat=0.0, **extra):
    r = {"id": "x", "disposition": disp, "categories": [], **extra}
    if cached is not None:
        r["_meta"] = {"usage": {"input_tokens": inp, "output_tokens": out}, "latency_s": lat, "cached": cached}
    return r


def test_summary_separates_live_from_replayed():
    recs = [rec("tasks", cached=False, inp=100, out=10, lat=2.0),
            rec("tasks", cached=False, inp=100, out=10, lat=4.0),
            rec("no_action", cached=True, inp=50, out=5, lat=9.0),
            rec("duplicate"),                                   # code decision, no LLM call
            rec("human_review", cached=False, inp=0, out=0, lat=1.0, error="boom", truncated=True)]
    s = run.summarise(recs, "m", wall_s=3.0)
    assert s["n_records"] == 5
    assert s["counts"] == {"tasks": 2, "no_action": 1, "duplicate": 1, "human_review": 1}
    assert s["errors"] == 1 and s["truncated"] == 1
    assert s["llm_calls"] == 4 and s["cached_calls"] == 1 and s["live_calls"] == 3
    assert s["live"]["input_tokens"] == 200 and s["live"]["output_tokens"] == 20
    assert s["live"]["latency_total_s"] == 7.0 and s["live"]["latency_mean_s"] == pytest.approx(7.0 / 3)
    assert s["replayed"]["input_tokens"] == 50 and s["replayed"]["latency_total_s"] == 9.0
    assert s["total_input_tokens"] == 250 and s["total_output_tokens"] == 25
    assert s["wall_clock_s"] == 3.0


def test_summary_all_cached_has_no_live_p95():
    s = run.summarise([rec("tasks", cached=True, inp=5, out=1, lat=1.0)], "m", wall_s=0.1)
    assert s["live"]["latency_p95_s"] is None and s["live_calls"] == 0


def test_summary_path_follows_predictions_name():
    import os
    assert run.summary_path_for("outputs/predictions_baseline.json") == os.path.join("outputs", "run_summary_baseline.json")
    assert run.summary_path_for("outputs/predictions_fewshot_stage2.json") == os.path.join("outputs", "run_summary_fewshot_stage2.json")
    assert run.summary_path_for("x.json") == os.path.join(".", "run_summary_x.json")


def test_unexpected_exception_becomes_human_review_not_crash(monkeypatch):
    def boom(*a, **k):
        raise KeyError("categories")
    monkeypatch.setattr(run, "classify_email", boom)
    recs = run.run_pipeline([mail("C1", BODY)], "baseline", "m", True, stage2=False, workers=1, fewshot_block=None)
    assert recs[0]["id"] == "C1" and recs[0]["disposition"] == "human_review" and recs[0]["categories"] == []
    assert recs[0]["error"].startswith("pipeline: KeyError")
