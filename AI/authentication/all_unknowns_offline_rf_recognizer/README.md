# All Unknowns Offline Random Forest Recognizer

Run from the repository root:

```powershell
& ".\.conda\python.exe" .\offline_rf_all_unknowns_recognizer.py
```

Select both:

1. **Model Type**: `Temporal Split` or `Random Split`.
2. **Unknown scenario (held-out user)**: the user excluded from that scenario's model.

The application loads only that saved scenario's `random_forest_model.pkl` and its
matching `experiment_summary.json` / `eer_summary.csv`. It does not fit, retrain,
combine, or modify any model. Each scenario requires the matching per-scenario
EER threshold. The aggregate average EER is never used as a decision threshold.

The experiment creates one seven-class model for each of the eight held-out
users. A selected model recognizes only the seven users listed as enrolled in
that scenario. The held-out person's label is not a class in the model. There is
no input-only way to choose the right held-out scenario, so the operator must
select it explicitly. The CSV `label` is read only after prediction to describe
ground truth and calculate optional test statistics; it does not select a model
or influence model features / predictions.

Select one or more valid 50-frame CSVs, then choose **Run Recognition**. Each
file is handled separately, so a malformed file is shown as an error without
preventing other files in the batch from being processed. Click a result row to
see all class probabilities. A candidate is accepted when its maximum class
probability is greater than or equal to that selected scenario's EER threshold;
otherwise it is rejected. The classifier has no explicit `Unknown` output
class. Therefore, a held-out identity may still receive a high-confidence
registered-user candidate and be falsely accepted; the threshold is not a
guarantee that all unknown people are rejected.

When labels match the selected experiment's enrolled users or held-out user,
batch statistics report correct registered accepts, correct held-out-Unknown
rejections, and labeled decision accuracy. Labels outside that scenario are
shown but are not included in that accuracy. Results are appended separately to
`all_unknowns_offline_recognizer_logs/recognition_log.jsonl`.

The EER thresholds were selected from each scenario's fixed test predictions.
They are experiment operating points, not independently calibrated production
security thresholds.
