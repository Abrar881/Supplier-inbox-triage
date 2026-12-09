import json
import types

from src import llm


def fake_client(contents, fail_times=0, refusal=None):
    """A pretend OpenAI client: records each call, can fail the first N times."""
    calls = {"n": 0, "kwargs": []}

    def create(**kw):
        calls["n"] += 1
        calls["kwargs"].append(kw)
        if calls["n"] <= fail_times:
            raise RuntimeError("boom")
        msg = types.SimpleNamespace(content=contents, refusal=refusal)
        usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)

    c = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    return c, calls


MSG, SCHEMA = [{"role": "user", "content": "hi"}], {"type": "object"}


def no_sleep(seconds):
    pass


def test_success_then_cache_hit_needs_no_client(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    c, calls = fake_client(json.dumps({"x": 1}))
    r1 = llm.call_structured(MSG, SCHEMA, "t", "m", client=c)
    assert r1["output"] == {"x": 1} and not r1["cached"] and r1["usage"]["input_tokens"] == 10
    r2 = llm.call_structured(MSG, SCHEMA, "t", "m", client=None)   # no client, no key needed
    assert r2["output"] == {"x": 1} and r2["cached"] and calls["n"] == 1


def test_use_cache_false_calls_the_api_again(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    c, calls = fake_client(json.dumps({"x": 1}))
    llm.call_structured(MSG, SCHEMA, "t", "m", client=c)
    r = llm.call_structured(MSG, SCHEMA, "t", "m", client=c, use_cache=False)
    assert not r["cached"] and calls["n"] == 2


def test_retries_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    c, calls = fake_client(json.dumps({"x": 1}), fail_times=2)
    waits = []
    r = llm.call_structured(MSG, SCHEMA, "t", "m", client=c, sleep=waits.append)
    assert r["output"] == {"x": 1} and calls["n"] == 3
    assert waits == [2, 4]                      # exponential backoff between attempts


def test_gives_up_after_three_and_does_not_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    c, calls = fake_client("{}", fail_times=99)
    r = llm.call_structured(MSG, SCHEMA, "t", "m", client=c, sleep=no_sleep)
    assert r["output"] is None and "boom" in r["error"] and calls["n"] == 3
    assert list(tmp_path.iterdir()) == []


def test_unparseable_output_is_error_and_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    c, _ = fake_client("not json")
    r = llm.call_structured(MSG, SCHEMA, "t", "m", client=c, sleep=no_sleep)
    assert r["output"] is None and r["error"]
    assert list(tmp_path.iterdir()) == []


def test_refusal_is_error(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    c, _ = fake_client(None, refusal="I can't help with that")
    r = llm.call_structured(MSG, SCHEMA, "t", "m", client=c, sleep=no_sleep)
    assert r["output"] is None and "refus" in r["error"].lower()


def test_missing_key_on_miss_is_error_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(llm, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "OPENAI_API_KEY" in llm.call_structured(MSG, SCHEMA, "t", "m")["error"]


def test_request_shape_and_temperature(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    c, calls = fake_client(json.dumps({"x": 1}))
    llm.call_structured(MSG, SCHEMA, "triage", "gpt-4.1-mini", client=c)
    kw = calls["kwargs"][0]
    assert kw["response_format"] == {"type": "json_schema",
                                     "json_schema": {"name": "triage", "schema": SCHEMA, "strict": True}}
    assert kw["temperature"] == 0
    llm.call_structured(MSG, SCHEMA, "triage", "gpt-5-mini", client=c)
    assert "temperature" not in calls["kwargs"][1]


def test_cache_key_changes_with_any_input():
    k = llm.cache_key("m", MSG, SCHEMA)
    assert k == llm.cache_key("m", MSG, SCHEMA)
    assert k != llm.cache_key("m2", MSG, SCHEMA)
    assert k != llm.cache_key("m", [{"role": "user", "content": "hi!"}], SCHEMA)


def test_estimate_cost_unknown_model_is_none(monkeypatch):
    monkeypatch.setattr(llm, "PRICES", {"m": (1.0, 4.0)})
    assert llm.estimate_cost("unknown", 100, 100) is None
    assert abs(llm.estimate_cost("m", 1_000_000, 500_000) - 3.0) < 1e-9


# ---- review fixes ----

def test_corrupted_cache_file_is_a_miss_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    key = llm.cache_key("m", MSG, SCHEMA, "t")
    (tmp_path / f"{key}.json").write_text('{"output": {"x"', encoding="utf-8")
    c, calls = fake_client(json.dumps({"x": 1}))
    r = llm.call_structured(MSG, SCHEMA, "t", "m", client=c)
    assert r["output"] == {"x": 1} and calls["n"] == 1


def test_failed_cache_write_still_returns_the_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))

    def locked(*a, **k):
        raise PermissionError("[WinError 5] Access is denied")
    monkeypatch.setattr(llm.os, "replace", locked)
    c, _ = fake_client(json.dumps({"x": 1}))
    r = llm.call_structured(MSG, SCHEMA, "t", "m", client=c)
    assert r["output"] == {"x": 1} and r["error"] is None


def test_parallel_calls_for_same_prompt_never_raise(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    c, _ = fake_client(json.dumps({"x": 1}))
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: llm.call_structured(MSG, SCHEMA, "t", "m", client=c,
                                                              use_cache=False), range(32)))
    assert all(r["output"] == {"x": 1} for r in results)
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


def test_empty_choices_is_error(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    resp = types.SimpleNamespace(choices=[], usage=None)
    c = types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=lambda **kw: resp)))
    r = llm.call_structured(MSG, SCHEMA, "t", "m", client=c)
    assert r["output"] is None and r["error"]


def test_real_client_has_sdk_retries_off(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(llm, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    made = {}

    def fake_openai(**kw):
        made.update(kw)
        return fake_client(json.dumps({"x": 1}))[0]
    monkeypatch.setattr(llm, "OpenAI", fake_openai)
    llm.call_structured(MSG, SCHEMA, "t", "m")
    assert made["max_retries"] == 0 and made["timeout"] > 0   # our loop is the only retry loop


def test_cache_key_includes_schema_name():
    assert llm.cache_key("m", MSG, SCHEMA, "a") != llm.cache_key("m", MSG, SCHEMA, "b")


def test_cache_file_with_null_output_is_a_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", str(tmp_path))
    key = llm.cache_key("m", MSG, SCHEMA, "t")
    (tmp_path / f"{key}.json").write_text('{"output": null}', encoding="utf-8")
    c, calls = fake_client(json.dumps({"x": 1}))
    r = llm.call_structured(MSG, SCHEMA, "t", "m", client=c)
    assert r["output"] == {"x": 1} and calls["n"] == 1
