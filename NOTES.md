# Submission notes: supplier inbox triage

Every number here comes from a file in `outputs/` or a script run recorded in the decision log. Numbers marked **estimate** are calculated (tokens × list price, or extrapolation), not measured.

## 1. Data findings

- **150 emails**, 39 with attachments (41 attachments, given as extracted text). Some are Spanish ("alargar los contratos", "4 reservas").
- **40 labels:** tasks 25, human_review 7, duplicate 5, no_action 3. Categories on tasks: contracts 12, contract_queries 10, stop_sales 9, special_offers 4. Three labels have more than one category.
- **Duplicates are not Message-ID repeats.** C032 duplicates C031 under a new Message-ID. Raw text has only 4 exact repeats. After normalisation (lowercase, strip tracking URLs and volatile bits, squash whitespace) there are **5 exact repeats, and they are exactly the 5 labelled duplicates** (C002→C001, C005→C004, C007→C006, C032→C031, C058→C057; C058 differs from C057 only in two tracking URLs).
- **Similar wording is not the same work.** On word-level similarity, 35 earlier/later pairs score ≥ 0.6 but are not exact. Labelled traps sit in that band: C091~C090 0.881, C091~C037 0.842, C090~C037 0.812 (same "Su Factura" invoice template, different bookings) and C092~C008 0.729 (virtual cards for different bookings). All four are labelled tasks, not duplicates. A similarity threshold alone would merge them.
- **Templates are everywhere.** Unlabelled pairs like C136~C067 (0.859: different Palladium hotels, stop sales vs re-open) and C146~C145 (0.893: different hotels' offers) share a reply template. 83/150 bodies contain quoted history.

## 2. Approach

Three stages, each doing what it is best at:

1. **Stage 1, code (`src/dedupe.py`).** An exact repeat (identical normalised body + attachments AND subject, ignoring Re:/Fwd:) → `duplicate` with no LLM call. Otherwise, earlier emails with word-level similarity (difflib ratio) ≥ 0.6 become candidates (top 3, best first). A cheap shingle prefilter makes this 0.5s instead of 8.0s, and drops no pair on this data (checked by brute force over all 11,175 pairs).
2. **Stage 2, LLM verifier.** For each candidate, best first: "is NEW the same operational content as EARLIER?" The prompt tells it to compare booking refs, invoice numbers, amounts, dates, room types, hotels and attachment contents, and to list differences before deciding. It stops at the first "duplicate". **If the call fails, the email is treated as new work**, because handling a repeat twice costs less than losing a request.
3. **Stage 3, LLM classifier.** One email at a time, strict JSON schema (structured outputs), temperature 0. The system prompt holds the brief's definitions and precedence rules near-verbatim. The disposition enum has **no `duplicate`**: one email alone cannot know it is a repeat, so only Stages 1–2 decide that.

Code-side safety checks: categories are de-duplicated and sorted, no_action is forced to `[]`, and an LLM error becomes `human_review` with an `error` field (visible, never dropped). Email text sits inside `<email>` delimiters that the content cannot close (`</email>` in the text is rewritten), and both prompts say the content is untrusted.

**Model:** `gpt-4.1-mini`. It is cheap, supports strict structured outputs and accepts temperature 0, which reduces run-to-run noise on a 20-item eval. I rejected the gpt-5.x minis because reasoning models don't accept temperature 0. OpenAI lists 4.1-mini as deprecated, but the committed cache keeps every result replayable.

**Rejected alternatives:**
- **Rules only** (keywords + similarity): weak on Spanish, on separating the latest message from quoted history, and on spotting missing information.
- **LLM only:** it can't see earlier emails, so it can't find repeats without huge prompts.
- **Embeddings for similarity:** an extra API cost, and a threshold that's harder to explain than "share of words in the same order".

## 3. Tune/eval split and its limits

The 40 labels are split 20 tune / 20 eval (`make_split.py`, seed 42). Near-copies are grouped first (connected components at similarity ≥ 0.5) and each group goes entirely to one side, so a near-copy of an eval email can't appear as a tune example. The 0.5 threshold was chosen after review found template leakage just under 0.6: tune's C011 shares the invoice template of eval's C037/C090/C091. At 0.5 the largest tune-to-eval similarity drops to 0.16. Groups are spread so both sides cover each disposition and task category.

- Eval: tasks 11, human_review 5, duplicate 3, no_action 1. Eval task categories: contracts 3, contract_queries 4, stop_sales 3, special_offers 1.
- **Limits:** 1 eval email = 5 percentage points. special_offers rests on 1 item and no_action on 1 item. All 3 eval duplicates are exact repeats, so the eval duplicate score measures Stage 1 only, never the LLM verifier. Few-shot examples come only from tune, and the code raises an error if a tune id is also an eval id (tested).

## 4. Results: baseline vs one change

- **Baseline:** zero-shot (the brief's rules only).
- **Change:** the same prompt plus 18 worked examples from the tune split (email excerpt → gold answer → gold rationale), placed in the system message. The 2 tune duplicates are skipped because the classifier can't output that label.
- Everything else is identical (model, temperature, schema, Stage 1 and 2). Both rows below include Stage 2.

| metric (eval, n = 20) | baseline | few-shot |
|---|---|---|
| Disposition accuracy | 12/20 (60.0%) | **14/20 (70.0%)** |
| Actionable missed (gold tasks/human_review predicted no_action/duplicate) | 6/16 (37.5%) | 5/16 (31.2%) |
| Duplicate precision / recall | 3/3, 3/3 | 3/3, 3/3 |
| Human review precision / recall | 2/3, 2/5 | 3/3, 3/5 |
| Category exact match where both say tasks | 5/6 | 7/7 |
| Category exact match over all gold tasks | 5/11 | 7/11 |

The floor (predict tasks/contracts for everything) is 11/20 accuracy with 0/16 missed. The baseline beats it by one email on accuracy and is worse on missed work.

**Is the change real?** Probably not provably. Only 4 eval emails flipped: few-shot fixed C011, C031 and C104 and broke C026. An exact two-sided sign test on those flips gives **p = 0.625**: a 3–1 split is common by chance. The +10 points is 2 emails. All the secondary metrics move the same way, but they come from the same 20 emails, so they're not independent evidence. I chose few-shot as the final system because it is at least as good on every metric at an affordable cost (section 7), and **the difference may be noise**. To claim a gain I would want 100+ fresh labelled emails.

Scored over all 40 labels, the final system gets 34/40. **Don't use that number:** the 20 tune emails are the few-shot examples, shown to the model with their answers. Only the 20 eval emails are a fair test.

Stage 2 changed **no eval email**. Eval scores with and without it are identical (`outputs/eval_fewshot.md` vs `eval_fewshot_stage2.md`).

## 5. Failure analysis

These are eval emails. I analysed them but did not change any prompt because of them, since that would invalidate the eval.

1. **Supplier invoices for a single booking → `no_action` (C037, C090, C091; both variants).** Each forwards an invoice for one booking with no explicit question. The model's rationale: "routine invoice transmission… does not require any action". The brief lists *booking invoice* under contract_queries and only treats a routine *paid* invoice as possible no_action. The model over-generalises "routine invoice". This is the dominant failure: few-shot predicted contract_queries for **no** eval email.
2. **C026, the one regression (baseline tasks → few-shot no_action).** The same invoice pattern. The few-shot examples may have pushed the model toward no_action on informational-looking forwards. This is plausible, not proven.
3. **C016 (gold human_review → no_action).** The latest text says no action is needed (stop sales must go through the channel manager), but the attached booking invoice is a separate item that conflicts with that. The model trusted the body and ignored the attachment.
4. **C024 (gold human_review [stop_sales, contract_queries] → tasks [stop_sales]).** The model took a clear stop-sale instruction at face value. The gold label wants review because missed stop sales had already affected bookings and dates need confirming. That is domain judgement the prompt doesn't encode.
5. **C090 vs C091.** These are near-identical bodies (0.881) for different bookings (4733840A, €794.26 vs 4440493A, €773.92). This is why Stage 2 compares references and amounts rather than trusting similarity. It correctly kept them apart.

**The next fix I would make** (not done, to keep the eval clean): a rule that a supplier invoice for a booking is contract_queries work even when nothing is asked, plus a rule that an attachment with its own request counts as content. Then measure on fresh labels.

## 6. Duplicate handling, and the limits of what I can claim

- **Stage 1:** 5 exact duplicates, all labelled correctly (eval duplicate precision and recall 3/3).
- **Stage 2:** 24 emails had candidates and 35 verifier calls ran with 0 errors. The verifier returned 2 duplicates and 33 not-duplicates:
  - **C019~C018 → duplicate:** the same "offer loaded, PDF attached" message resent 9 minutes later. Correct on reading.
  - **C068~C051 → duplicate:** a reminder of the same trade-fair meeting request ("please disregard if a response has already been sent"). Correct: the brief makes a repeat a duplicate even when the original was no_action.
  - **All 4 labelled traps → not duplicate**, with reasons citing the different booking references, guests, invoice numbers and amounts.
  - C136~C067 and C146~C145 → not duplicate (different hotels and actions). Correct.
- **How to read this:** Stage 2 is **hand-checked (all 35 verdicts) plus 4 labelled negatives, not a measured accuracy.** No labelled duplicate ever reaches Stage 2 (all 5 are exact, caught by code), so its recall on true near-duplicates is untested. The 0.6 threshold was set by hand inspection for the same reason. Below it are pairs with the same template but different content. A low threshold costs at most one cheap extra LLM call per pair.

## 7. Cost and latency

**Measured** (token counts from the API, latency from the run summaries):

| run | LLM calls | input / output tokens | mean / p95 latency per call | wall clock (4 workers) |
|---|---|---|---|---|
| Baseline classifier, 150 emails (`run_summary_baseline.json`) | 145 | 228,575 / 22,975 | 3.0s / 5.0s | 132.7s |
| Few-shot classifier, 150 emails (`run_summary_fewshot.json`) | 145 | 1,372,625 / 20,811 | 2.7s / 4.4s | 106.3s |
| Stage 2 verifier (`run_summary_fewshot_stage2.json`, live part) | 35 | 58,029 / 7,357 | 4.3s / 7.4s | 42.8s (whole run, rest cached) |

Few-shot adds about 7,100 tokens of examples to every call (**estimate**: 28,371 characters ÷ 4), so the run used 6× the baseline's input tokens (measured), yet latency did not rise, probably thanks to OpenAI's automatic prompt caching of the shared prefix.

**Estimated** (tokens × list price for gpt-4.1-mini, $0.40 / $1.60 per 1M input/output tokens, checked 2026-12-09; the cached-input discount is ignored, so the real cost should be lower):

- A full fresh run of the final system (few-shot + Stage 2) costs **$0.61** per 150 emails, or **≈ $4.06 per 1,000 emails**.
- Baseline + Stage 2: **$0.16** per 150, or **≈ $1.08 per 1,000**. Few-shot costs about 4× more for a gain that may be noise. In production I'd either trim the examples to the hard cases or rely on prompt caching.
- Throughput: about 12 minutes per 1,000 emails at 4 workers, extrapolated from 106.3s per 150 emails (classifier only).
- My estimate before the few-shot run (characters ÷ 4) predicted about $0.41 extra; the measured extra was $0.45.

A replay from `cache/` costs $0 and takes about 0.4s (all 178 calls replayed in the baseline + Stage 2 run).

## 8. Extra output fields

The brief allows extra fields. The evaluator ignores them, and each one makes a decision checkable:

| field | meaning |
|---|---|
| `evidence` | short quote from the email, in its original language |
| `latest_request_summary` | English summary of the latest substantive message |
| `missing_or_conflicting` | what is missing or conflicting (empty unless it matters) |
| `rationale` | why this disposition and these categories |
| `duplicate_of` | id of the earlier email this repeats (Stage 1 or 2) |
| `duplicate_reason` | Stage 2's reason when it found a duplicate |
| `verified_not_duplicate_of` | candidates Stage 2 checked and found different |
| `verifier_error` / `error` | an LLM call that failed (the email goes to new work / human_review) |
| `truncated` | present only if the email exceeded 15,000 characters (none of the 150 did) |

## 9. Production thoughts

- **Human in the loop on `human_review`.** Route it to a queue with the summary, evidence and "missing or conflicting" list shown, and record the human's final label as new training and eval data.
- **Monitor the actionable-missed rate**, not just accuracy. A dropped stop-sale means selling rooms that don't exist. Sample a few no_action emails a day for spot-checks, since that's where silent losses hide.
- **More labels.** Twenty eval emails can't separate two prompts (p = 0.625). The first investment is 100–200 more labels, including labelled near-duplicate pairs, so Stage 2 can be measured instead of hand-checked.
- **Threading.** Use In-Reply-To/References to link replies and strip quoted history before matching. That would cut false candidates from shared templates and quoted text.
- **PII.** Emails contain guest names, booking references and bank details. In production: a data-processing agreement with the LLM provider, no training on our data, redaction where possible, a retention policy for `cache/`, and no raw email text in logs.
- **Model drift.** Pin the model version, re-run the eval before upgrading, and keep the cache so old decisions can be reproduced.
- **Known small gaps (from the final code review, deferred):** client errors like a bad API key are retried (about 6s wasted); a duplicate verdict isn't cross-checked against a non-empty `differences` list; "earlier" means file order, not sent date (2 adjacent date inversions in the data, neither in a candidate pair); the evaluator rejects files saved with a UTF-8 BOM.
- **Robustness already in place:** retries with backoff, failures routed to people rather than dropped, keyless replay, and a run summary that separates real spend from replayed spend.

## 10. Time spent

About **3.5 hours of build time**: code, runs, evaluation and write-up. Commit timestamps run 22:33 → 01:56 on 8–9 Dec. Before that, I spent some untracked time reading the brief, exploring the data and designing the approach. With a strict 2-hour cap I would have stopped after the baseline, evaluator and one comparison, and listed the Stage 2 duplicate verifier as future work.

## 11. Approach and AI tool use

I built this with **Claude Code** (Anthropic's coding assistant) as a pair programmer.

- **What I decided:** the hybrid three-stage design (chosen over rules-only and LLM-only after comparing trade-offs), the "brief rules only vs + labelled examples" experiment, the split rules, the failure-is-new-work policy for the verifier, and the final choice of variant. I ran every key command myself: the full baseline and few-shot runs, the evaluator and the comparison, plus all git operations.
- **What the assistant did:** most of the code drafting, test-first (each function's test was written and seen to fail before the code), the data measurements, and first drafts of these notes. It kept a decision log I reviewed, and it flagged judgement calls ("rulings") for me to accept or change.
- **How I checked the output:**
  - **Tests:** 77 pytest tests, no network needed. They cover the eval-leakage guard, prompt delimiter injection, error fallbacks, the live-vs-replayed cost accounting and evaluator validation.
  - **The evaluator:** standalone, imports nothing from the pipeline, validated against gold-as-predictions (20/20) and the trivial floor (11/20).
  - **Hand inspection:** smoke runs read line by line, all 35 Stage 2 verdicts compared with the email text, and failure cases read in full.
  - **Independent reviews:** a fresh-context AI reviewer read the code at milestones, and the fixes it prompted have their own tests.
  - **Reproducibility:** a keyless replay produced identical predictions.
- **Things the checks caught:** template leakage between tune and eval (fixed by grouping at 0.5), a wrong ID in my own notes, a split that put zero stop_sales tasks in eval, and a replay that would have overwritten the measured cost figures, and (final review) a delimiter guard that only caught lower-case `</email>` plus an unhandled exception path that could abort a run. Both were fixed test-first, and predictions were unchanged.
