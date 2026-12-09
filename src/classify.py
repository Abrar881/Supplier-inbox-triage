"""Stage 3: classify one email with the LLM and turn the reply into a prediction record."""
from src.llm import call_structured
from src.prompts import CLASSIFY_SCHEMA, build_classify_messages

SCHEMA_NAME = "email_triage"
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
