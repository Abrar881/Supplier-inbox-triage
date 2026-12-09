"""One door to the LLM: cached, retrying, structured-output calls.

Every result that succeeds is saved in cache/<sha256>.json, so a second run with
the same prompt is free, instant and identical, and works with no API key.
Failures come back as {"error": ...} instead of raising, so one bad email can
never crash a run.
"""
import hashlib
import json
import os
import threading
import time
import uuid

from dotenv import load_dotenv
from openai import OpenAI

CACHE_DIR = "cache"
MAX_RETRIES = 3
TIMEOUT_S = 60
_cache_lock = threading.Lock()   # Windows can't replace a file another thread has open

# USD per 1M (input, output) tokens. ESTIMATE SOURCE: copied by hand from
# OpenAI's public pricing page on 2026-12-09 (standard tier; ignores the cheaper
# cached-input rate, so real cost can be LOWER than this estimate).
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
}


def supports_temperature(model: str) -> bool:
    """Reasoning models (o-series, gpt-5 family) reject a temperature setting."""
    return not (model.startswith("o") or model.startswith("gpt-5"))


def cache_key(model: str, messages: list[dict], schema: dict, schema_name: str = "") -> str:
    """Same request -> same key; change anything -> new key.
    (temperature is decided by the model name, which is already in the key.
    Any new request parameter added later must be added here too.)"""
    payload = json.dumps({"model": model, "messages": messages, "schema": schema,
                          "schema_name": schema_name}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def _cache_path(key: str) -> str:
    return os.path.join(CACHE_DIR, key + ".json")


def _read_cache(key: str) -> dict | None:
    """A missing, unreadable or corrupted cache file is just a miss."""
    path = _cache_path(key)
    try:
        with _cache_lock, open(path, encoding="utf-8") as f:
            hit = json.load(f)
    except (OSError, ValueError):
        return None
    return hit if isinstance(hit, dict) and isinstance(hit.get("output"), dict) else None


def _write_cache(key: str, result: dict) -> None:
    """Best effort: if the write fails, we still have the answer, just not cached."""
    tmp = f"{_cache_path(key)}.{uuid.uuid4().hex}.tmp"
    try:
        with _cache_lock:
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            os.replace(tmp, _cache_path(key))   # all-or-nothing: no half-written cache files
    except OSError:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _result(output=None, error=None, input_tokens=0, output_tokens=0, latency_s=0.0, cached=False):
    return {"output": output, "error": error,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            "latency_s": latency_s, "cached": cached}


def call_structured(messages, schema, schema_name, model, use_cache=True, client=None, sleep=time.sleep):
    key = cache_key(model, messages, schema, schema_name)
    if use_cache:
        hit = _read_cache(key)
        if hit is not None:
            hit["cached"] = True
            return hit

    if client is None:                         # only now do we need a key
        load_dotenv()
        if not os.environ.get("OPENAI_API_KEY"):
            return _result(error="OPENAI_API_KEY not set (cache miss)")
        client = OpenAI(max_retries=0, timeout=TIMEOUT_S)   # our loop below is the only retry loop

    extra = {"temperature": 0} if supports_temperature(model) else {}
    response_format = {"type": "json_schema",
                       "json_schema": {"name": schema_name, "schema": schema, "strict": True}}

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, response_format=response_format, **extra)
        except Exception as e:                 # network, rate limit, server error...
            last_error = f"{type(e).__name__}: {e}"
            if attempt < MAX_RETRIES:
                sleep(2 ** attempt)            # wait 2s, then 4s
            continue
        latency = round(time.perf_counter() - start, 3)
        usage = getattr(response, "usage", None)
        tokens = {"input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                  "output_tokens": getattr(usage, "completion_tokens", 0) or 0}
        if not getattr(response, "choices", None):
            return _result(error="empty response (no choices)", latency_s=latency, **tokens)
        message = response.choices[0].message

        if getattr(message, "refusal", None):
            return _result(error=f"model refused: {message.refusal}", latency_s=latency, **tokens)
        try:
            output = json.loads(message.content)
        except (TypeError, ValueError) as e:
            return _result(error=f"unparseable output: {e}", latency_s=latency, **tokens)

        result = _result(output=output, latency_s=latency, **tokens)
        _write_cache(key, result)              # only successes are cached
        return result

    return _result(error=f"failed after {MAX_RETRIES} attempts: {last_error}")
