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
