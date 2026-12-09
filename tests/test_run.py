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


def test_stage2_not_available_yet():
    with pytest.raises(NotImplementedError):
        run.run_pipeline([mail("C1", BODY)], "baseline", "m", True, stage2=True, workers=1, fewshot_block=None)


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
