# Evaluation report

- a: `outputs/predictions_baseline_stage2.json`
- b: `outputs/predictions_fewshot_stage2.json`
- gold: `data/labelled_examples.json`
- ids: `data/split.json:eval`

## Validation: A

- Total problems: 0

## Validation: B

- Total problems: 0

## Scores: A

- Disposition accuracy: 12/20 (60.0%)
- Actionable missed (gold tasks/human_review, predicted no_action/duplicate/missing/invalid): 6/16 (37.5%) (C011, C016, C037, C090, C091, C104)
- Duplicate precision: 3/3 (100.0%)
- Duplicate recall: 3/3 (100.0%)
- Human review precision: 2/3 (66.7%)
- Human review recall: 2/5 (40.0%)

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | duplicate | human_review | no_action | tasks |
|---|---|---|---|---|
| duplicate | 3 | 0 | 0 | 0 |
| human_review | 0 | 2 | 2 | 1 |
| no_action | 0 | 0 | 1 | 0 |
| tasks | 0 | 1 | 4 | 6 |

Categories (scored only where gold and prediction are both tasks):

- Exact set match: 5/6 (83.3%)
- Exact set match over all gold tasks: 5/11 (45.5%)

| category | tp | fp | fn | precision | recall |
|---|---|---|---|---|---|
| contract_queries | 0 | 0 | 1 | n/a (0/0) | 0/1 (0.0%) |
| contracts | 1 | 1 | 0 | 1/2 (50.0%) | 1/1 (100.0%) |
| special_offers | 1 | 0 | 0 | 1/1 (100.0%) | 1/1 (100.0%) |
| stop_sales | 3 | 0 | 0 | 3/3 (100.0%) | 3/3 (100.0%) |

## Scores: B

- Disposition accuracy: 14/20 (70.0%)
- Actionable missed (gold tasks/human_review, predicted no_action/duplicate/missing/invalid): 5/16 (31.2%) (C016, C026, C037, C090, C091)
- Duplicate precision: 3/3 (100.0%)
- Duplicate recall: 3/3 (100.0%)
- Human review precision: 3/3 (100.0%)
- Human review recall: 3/5 (60.0%)

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | duplicate | human_review | no_action | tasks |
|---|---|---|---|---|
| duplicate | 3 | 0 | 0 | 0 |
| human_review | 0 | 3 | 1 | 1 |
| no_action | 0 | 0 | 1 | 0 |
| tasks | 0 | 0 | 4 | 7 |

Categories (scored only where gold and prediction are both tasks):

- Exact set match: 7/7 (100.0%)
- Exact set match over all gold tasks: 7/11 (63.6%)

| category | tp | fp | fn | precision | recall |
|---|---|---|---|---|---|
| contract_queries | 0 | 0 | 0 | n/a (0/0) | n/a (0/0) |
| contracts | 3 | 0 | 0 | 3/3 (100.0%) | 3/3 (100.0%) |
| special_offers | 1 | 0 | 0 | 1/1 (100.0%) | 1/1 (100.0%) |
| stop_sales | 3 | 0 | 0 | 3/3 (100.0%) | 3/3 (100.0%) |

## A vs B (disposition, same ids)

- A right, B wrong: 1 (C026)
- A wrong, B right: 3 (C011, C031, C104)
- Sign test p-value (two-sided): 0.625
