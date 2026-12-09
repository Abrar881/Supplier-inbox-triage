# Evaluation report

- pred: `outputs/predictions_baseline_stage2.json`
- gold: `data/labelled_examples.json`
- ids: `data/split.json:eval`

## Validation

- Total problems: 0

## Scores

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
