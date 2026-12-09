"""LLM steps on one email: Stage 2 (is it a duplicate of an earlier one?) and Stage 3 (classify it)."""
from src.llm import call_structured
from src.prompts import CLASSIFY_SCHEMA, VERIFY_SCHEMA, build_classify_messages, build_verify_messages

SCHEMA_NAME = "email_triage"
VERIFY_SCHEMA_NAME = "duplicate_check"
ANSWER_FIELDS = ["evidence", "latest_request_summary", "missing_or_conflicting", "rationale"]


def classify_email(email: dict, fewshot_block: str | None, model: str,
                   use_cache: bool = True, client=None) -> dict:
    """One email -> {id, disposition, categories, evidence, ..., _meta}.

    Never raises for an LLM problem: a failed call becomes human_review with an "error" field,
    so a person looks at it and the failure stays visible in the output and run summary.
    """
    messages, truncated = build_classify_messages(email, fewshot_block)
    result = call_structured(messages, CLASSIFY_SCHEMA, SCHEMA_NAME, model,
                             use_cache=use_cache, client=client)
    meta = {"usage": result["usage"], "latency_s": result["latency_s"], "cached": result["cached"]}

    if result["error"]:
        record = {"id": email["id"], "disposition": "human_review", "categories": [],
                  "error": result["error"]}
    else:
        out = result["output"]
        categories = sorted(set(out["categories"]))          # a set: no repeats, stable order
        if out["disposition"] == "no_action":
            categories = []                                  # brief: empty array for no_action
        record = {"id": email["id"], "disposition": out["disposition"], "categories": categories}
        record.update({field: out[field] for field in ANSWER_FIELDS})

    if truncated:
        record["truncated"] = True
    record["_meta"] = meta
    return record


def verify_duplicate(new_email: dict, old_email: dict, model: str,
                     use_cache: bool = True, client=None) -> dict:
    """Stage 2: does new_email repeat old_email's operational content?

    On an LLM error the answer is NOT a duplicate (error recorded): handling a repeat twice
    costs less than silently dropping real work.
    """
    result = call_structured(build_verify_messages(new_email, old_email), VERIFY_SCHEMA,
                             VERIFY_SCHEMA_NAME, model, use_cache=use_cache, client=client)
    meta = {"usage": result["usage"], "latency_s": result["latency_s"], "cached": result["cached"]}
    if result["error"]:
        return {"is_duplicate": False, "reason": "", "differences": [],
                "error": result["error"], "_meta": meta}
    out = result["output"]
    return {"is_duplicate": out["is_duplicate"], "reason": out["reason"],
            "differences": out["differences"], "error": None, "_meta": meta}
