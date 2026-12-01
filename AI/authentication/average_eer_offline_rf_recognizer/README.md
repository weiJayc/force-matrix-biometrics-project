# Average EER Offline RF Recognizer

## Build the two eight-class models

Run once from the repository root:

```powershell
& ".\.conda\python.exe" -m AI.authentication.average_eer_offline_rf_recognizer.train_models
```

The builder creates separate artifacts under this package's `models/` folder.
It refuses to overwrite those artifacts unless `--force` is supplied. It does
not rerun either All Unknowns experiment or modify their outputs.

## Start the GUI

```powershell
& ".\.conda\python.exe" .\offline_rf_average_eer_recognizer.py
```

Choose **Temporal Split** or **Random Split**, select one or more 50-frame CSV
files, then click **Run Recognition**. The result table shows the predicted
user, maximum class probability, threshold, and accept/reject decision. Select
a row to see all class probabilities. A malformed CSV is reported separately
and does not prevent other files in the batch from being processed.

CSV `label` values are read only after prediction for optional evaluation.
They never affect the model, selected split, or threshold. Results are appended
to `average_eer_offline_rf_recognizer_logs/recognition_log.jsonl`.

## Threshold source and interpretation

The tool reads both `all_unknowns_average_eer_summary.csv` and
`all_unknowns_average_eer_curve.csv` from the matching split's existing
experiment output. It validates the saved summary values, curve schema and
eight-scenario data, and verifies that the metadata points to those same files.
The summary records the EER and Threshold at the intersection of the pointwise
mean FAR and mean FRR curves. The loader does not recompute EER, average the
eight scenario thresholds, or use the arithmetic mean of scenario EERs as a
Confidence Threshold.

The paired values are:

| Model | Mean-curve EER | Threshold |
|---|---:|---:|
| Temporal Split | 0.37356862 | 0.54065559 |
| Random Split | 0.24398975 | 0.62028175 |

The separately reported arithmetic mean of the eight scenario EERs is 0.37582034
for Temporal and 0.23983994 for Random; those values do not have a single
corresponding curve-intersection threshold.

Both experiments use maximum `predict_proba` class probability as the score;
the score increases with confidence and acceptance is `score >= threshold`.
The threshold was measured on seven-class scenario models. This tool applies
the requested paired threshold to separate eight-class models, so the score
definition matches but calibration on the eight-class models has not been
independently measured. The result is a research prototype operating point,
not a certified security threshold. Unknown people can still be accepted as
one of the eight classes if their score exceeds the threshold.

In the current smoke test, one `background` CSV was accepted as `Tiffany`
by the Temporal model (score 0.55 versus threshold 0.54065559), while the
Random model rejected it (score 0.59 versus threshold 0.62028175). This is
an example of the calibration limitation, not evidence that background noise
represents every unknown person.
