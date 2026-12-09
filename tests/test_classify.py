from src import classify

E = {"id": "C1", "subject": "S", "from": "f", "date": "d", "body": "b", "attachments": []}

BASE = {"evidence": "e", "latest_request_summary": "s", "missing_or_conflicting": [], "rationale": "r"}


def fake(output=None, error=None, cached=False):
    return lambda *a, **k: {"output": output, "error": error,
                            "usage": {"input_tokens": 1, "output_tokens": 1}, "latency_s": 0.1, "cached": cached}


def test_no_action_categories_forced_empty(monkeypatch):
    monkeypatch.setattr(classify, "call_structured", fake({**BASE, "disposition": "no_action", "categories": ["contracts"]}))
    assert classify.classify_email(E, None, "m")["categories"] == []


def test_categories_deduplicated_and_sorted(monkeypatch):
    out = {**BASE, "disposition": "tasks", "categories": ["stop_sales", "contracts", "stop_sales"]}
    monkeypatch.setattr(classify, "call_structured", fake(out))
    assert classify.classify_email(E, None, "m")["categories"] == ["contracts", "stop_sales"]


def test_llm_error_falls_back_to_human_review(monkeypatch):
    monkeypatch.setattr(classify, "call_structured", fake(error="timeout"))
    r = classify.classify_email(E, None, "m")
    assert r["disposition"] == "human_review" and r["categories"] == [] and r["error"] == "timeout"
    assert "_meta" in r


def test_success_record_has_id_fields_and_meta(monkeypatch):
    monkeypatch.setattr(classify, "call_structured", fake({**BASE, "disposition": "tasks", "categories": ["contracts"]}, cached=True))
    r = classify.classify_email(E, None, "m")
    assert r["id"] == "C1" and r["evidence"] == "e" and "error" not in r
    assert r["_meta"] == {"usage": {"input_tokens": 1, "output_tokens": 1}, "latency_s": 0.1, "cached": True}
    assert "truncated" not in r


def test_truncated_flag_only_when_truncated(monkeypatch):
    monkeypatch.setattr(classify, "call_structured", fake({**BASE, "disposition": "tasks", "categories": []}))
    long_email = {**E, "body": "x" * 20000}
    assert classify.classify_email(long_email, None, "m")["truncated"] is True


# --- Task 6: few-shot examples come from tune ids only -------------------------------------

LABELS = [
    {"id": "T1", "disposition": "tasks", "categories": ["stop_sales"], "rationale": "r"},
    {"id": "T2", "disposition": "duplicate", "categories": [], "rationale": "r"},
    {"id": "V1", "disposition": "no_action", "categories": [], "rationale": "r"},
]


def test_fewshot_rejects_eval_ids():
    import pytest
    from run import load_fewshot_examples
    with pytest.raises(ValueError):
        load_fewshot_examples({"tune": ["T1", "V1"], "eval": ["V1"]}, LABELS)


def test_fewshot_uses_tune_only_and_skips_duplicates():
    from run import load_fewshot_examples
    examples = load_fewshot_examples({"tune": ["T1", "T2"], "eval": ["V1"]}, LABELS)
    assert [e["id"] for e in examples] == ["T1"]


# --- Task 7: Stage 2 duplicate verifier --------------------------------------------------

def test_verify_error_means_not_duplicate(monkeypatch):
    monkeypatch.setattr(classify, "call_structured", fake(error="timeout"))
    v = classify.verify_duplicate(E, {**E, "id": "C0"}, "m")
    assert v["is_duplicate"] is False and v["error"] == "timeout"
    assert "_meta" in v


def test_verify_success_passes_verdict_through(monkeypatch):
    out = {"is_duplicate": True, "reason": "same invoice", "differences": []}
    monkeypatch.setattr(classify, "call_structured", fake(out))
    v = classify.verify_duplicate(E, {**E, "id": "C0"}, "m")
    assert v["is_duplicate"] is True and v["reason"] == "same invoice" and v["error"] is None
