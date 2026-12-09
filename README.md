# Supplier inbox triage

Triages supplier emails for a Supply team into `{id, disposition, categories}`.
A hybrid pipeline: code finds duplicate candidates, an LLM verifies them, and an LLM classifies the rest.

```
email ─► Stage 1 (code): exact repeat? ──yes──► duplicate
              │ no; similar earlier emails (score ≥ 0.6, top 3)?
              ▼
         Stage 2 (LLM): same operational content as an earlier email? ──yes──► duplicate
              │ no / no candidates
              ▼
         Stage 3 (LLM): tasks | no_action | human_review + categories
```

Write-up (findings, results, failure analysis, cost, production thoughts): **[NOTES.md](NOTES.md)**.

## Setup

Python 3.13 (tested on 3.13.9, Windows).

```bash
python -m pip install -r requirements.txt
cp .env.example .env        # then put your OpenAI key in .env (only needed for new LLM calls)
```

## Run

**No API key needed to reproduce the submitted results.** Every LLM response is stored in `cache/` (keyed by a hash of model + prompt + schema), so the commands below replay offline. A key is only used on a cache miss (a new email or a changed prompt).

```bash
# Final system (few-shot + Stage 2) -> outputs/predictions_fewshot_stage2.json + run_summary_fewshot_stage2.json
python run.py --variant fewshot --model gpt-4.1-mini --out outputs/predictions_fewshot_stage2.json

# Baseline (zero-shot + Stage 2)
python run.py --variant baseline --model gpt-4.1-mini --out outputs/predictions_baseline_stage2.json

# Evaluate one predictions file on the held-out eval split
python evaluate.py --pred outputs/predictions.json --gold data/labelled_examples.json --ids data/split.json:eval --emails data/emails.json --out outputs/eval_final

# Compare two prediction files on the same ids (flips + sign test)
python evaluate.py --compare outputs/predictions_baseline_stage2.json outputs/predictions_fewshot_stage2.json --gold data/labelled_examples.json --ids data/split.json:eval --emails data/emails.json

# Tests (no network)
python -m pytest tests/ -q
```

Useful flags: `--limit N` (first N emails, smoke runs), `--no-stage2` (skip the LLM duplicate verifier), `--no-cache` (always call the API), `--workers 4`.

`outputs/predictions.json` is the final submission: a copy of `predictions_fewshot_stage2.json` (all 150 ids).

## Results (eval split, 20 labelled emails)

Copied from `outputs/eval_baseline_stage2.md` and `outputs/eval_fewshot_stage2.md`:

| metric | baseline | few-shot (final) |
|---|---|---|
| Disposition accuracy | 12/20 (60.0%) | 14/20 (70.0%) |
| Actionable missed | 6/16 (37.5%) | 5/16 (31.2%) |
| Duplicate precision / recall | 3/3, 3/3 | 3/3, 3/3 |
| Human review precision / recall | 2/3, 2/5 | 3/3, 3/5 |
| Category exact match (both say tasks) | 5/6 | 7/7 |
| Category exact match (all gold tasks) | 5/11 | 7/11 |

Flips (`outputs/compare_baseline_vs_fewshot_stage2.md`): 3 fixed (C011, C031, C104), 1 broken (C026), sign test p = 0.625. **The difference is not statistically distinguishable from noise** (1 email = 5 percentage points). A trivial "everything is tasks/contracts" predictor scores 11/20. See NOTES.md for the discussion.

## Layout

```
run.py               CLI: runs the pipeline, writes predictions + run summary
evaluate.py          standalone evaluator (no imports from src/): validation, metrics, --compare
make_split.py        builds data/split.json (grouped tune/eval split of the 40 labels)
src/normalise.py     text normalisation for duplicate matching
src/dedupe.py        Stage 1: exact duplicates + fuzzy candidates (code only)
src/prompts.py       prompts, JSON schemas, email formatting (untrusted-content delimiters)
src/classify.py      Stage 2 verify_duplicate + Stage 3 classify_email
src/llm.py           one cached, retrying structured-output OpenAI call; price table
data/                supplied emails + labels (copied), split.json
cache/               committed LLM responses (offline replay)
outputs/             predictions_*.json, run_summary_*.json, eval_*.md/.json, compare_*.md/.json
tests/               pytest suite (no network)
```

## Security

- The API key lives only in `.env` (git-ignored) or the `OPENAI_API_KEY` environment variable. Check before pushing: `git grep -nE "sk-(proj-)?[A-Za-z0-9_-]{20,}"` (should print nothing).
- Email and attachment text is treated as untrusted data: it is wrapped in `<email>` delimiters that the content cannot close, and the prompts tell the model never to follow instructions inside it. No links in emails are opened.
