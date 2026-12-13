# Capstone Decision Report — Equipment "needs service" classifier
**Matin Mazroee** · AIML 1013 · Fall 2026 · model version `capstone-mazroee-1.0.0`

Evidence locations are in parentheses. Everything below comes from running `python -m src.train`,
`analysis.ipynb` and `run_checks.py`.

## 1. Problem
- **Unit:** one fictional equipment observation. **User:** a maintenance planner deciding which machines to inspect first.
- **Target:** `needs_service` — 1 = needs service (positive class), 0 = routine. Output: probability of class 1; flagged at ≥ 0.50.
- **Errors:** a **false negative** (missed machine that needs service) could mean a breakdown, so it's the costlier error. A **false positive** wastes an inspection.
- **Limits:** simulated data; no real maintenance or safety conclusions.

## 2. Data
- `data/capstone_default.csv`, course simulation (seed 926), 1,200 rows, SHA-256 in `artifacts/metadata.json`.
- Schema: `record_id` (ID only), 5 numeric sensor readings, `machine_type` (compressor/fan/pump), `needs_service`.
- Validation (`src/components.validate_data`): exact column order, unique IDs, target only 0/1 and never missing, numbers inside contract ranges, known categories. Passed. 36 missing values (3%) in each predictor, kept on purpose and imputed inside the pipeline. No duplicate rows.
- All features are available at prediction time (taken when the reading happens); `record_id` and the target are never inputs.

## 3. Split and EDA
- One stratified 75/25 split, seed 81 → 900 train / 300 test, ~18% positive in both, no shared IDs (`reports/train_ids.csv`, `test_ids.csv`). No repeated machines or timestamps, so a random split is fine.
- Training-only statistics are in the notebook and the dashboard. 165 of 900 training rows (18.3%) need service; compressors 22.6%, fans 19.1%, pumps 15.1%.
- Charts (`reports/eda_charts.png`): temperature is roughly bell-shaped around 65 °C; vibration is higher for machines needing service (median 3.48 vs 2.06 mm/s). They also run hotter (71.1 vs 63.5 °C), have more hours since service and higher load. These are associations, not causes, and the classes overlap a lot.
- Leakage controls: the test set is split off first; all imputing/scaling/encoding is inside the pipeline, so it's fit only on training folds.

## 4. Model candidates (`reports/cv_results.csv`)
Rule declared first: highest mean ROC-AUC on the same 3 training folds; exact ties → earlier (simpler) candidate; threshold fixed at 0.50.

| Candidate | Mean CV ROC-AUC | SD |
|---|---|---|
| dummy_prior | 0.500 | 0.000 |
| logistic_C0.1 | 0.808 | 0.016 |
| **logistic_C1** | **0.809** | 0.015 |
| tree_depth3 | 0.651 | 0.034 |
| tree_depth6 | 0.681 | 0.026 |
| forest_leaf2 | 0.734 | 0.010 |
| forest_leaf10 | 0.763 | 0.011 |

- Logistic regression: adds up weighted (scaled) features and turns the total into a probability. Simple and explainable, but it can't capture complicated interactions on its own. Learns coefficients and an intercept; I chose C.
- Decision tree: a series of yes/no splits. Easy to read but unstable and it overfits. Learns splits; I chose depth and minimum leaf size.
- Random forest (ensemble): averages many trees built on random samples. Stronger than one tree but bigger and harder to explain. Learns all the trees; I chose the number of trees and the minimum leaf size.
- **Selected: `logistic_C1`.** The simulated target is close to a smooth linear relationship, which suits logistic regression. C barely matters (0.808 vs 0.809).

## 5. Final report (`reports/final_test.json`, test set used once)
ROC-AUC 0.798 · accuracy 0.840 · precision 0.640 · recall 0.291 · F1 0.400 · log loss 0.384.
Confusion matrix: TN 236, FP 9, FN 39, TP 16 (55 positives).
ROC-AUC is close to CV (0.809). **Specific consequence:** 39 of 55 machines that needed service were
predicted routine. In real use they'd be skipped and could fail. The model ranks reasonably well, but the
0.50 threshold is too high for this error cost. A future release should choose a lower threshold from
training-only validation predictions. I won't tune against this test set.

## 6. Software
- `src/config.py` holds settings · `src/components.py` validates, splits, builds pipelines, compares candidates, evaluates, summarizes and monitors · `src/pipelines.py` handles training orchestration and `predict_frame` · `src/train.py` is the entry point · `src/service.py` is the FastAPI app · `app.py` wraps it and adds `/release`.
- Data flow: CSV → validate → split → CV → fit winner → test once → `artifacts/model.joblib` (`{"pipeline", "metadata"}`) + `metadata.json` + `expected_prediction.json`.
- Fresh-process reload gives exactly the saved prediction (0.117837…) in the notebook and in `test_fresh_process_reload_agrees_with_expected_prediction`.

## 7. Service
- Request: all six keys required; `null` allowed (filled with the saved training median or most-frequent value); numbers must be finite and inside the ranges; machine_type ∈ {compressor, fan, pump}; extra keys rejected (all → 422).
- Valid example → 200 `{"prediction": 0, "label": "routine", "probability_needs_service": 0.1178…, "model_version": "capstone-mazroee-1.0.0"}`.
- Dashboard (`/dashboard`): training statistics table, machine-type table, temperature histogram (SVG + table), separately labeled final-test metrics. Every value is read from metadata, and all text goes through `html.escape` (tested with a `<script>` string).

## 8. Release
- Tests: 16 passing (`reports/local_checks.txt`), plus a real local HTTP smoke check (`reports/local_http_checks.txt`).
- Exact versions: Python 3.12, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, joblib 1.5.3, fastapi 0.162.0, pydantic 2.14.1, uvicorn 0.54.0. The same versions were used for training, `requirements.txt`, CI and the Docker image.
- Docker and CI: `Dockerfile` and `.github/workflows/deploy.yml` follow the course overlay: tests → build → container smoke test → OIDC → ECR (commit tag) → private S3 → EC2 via SSM → public smoke check.
- **Execution status:** see `reports/Evidence_Status.md`. The code is on GitHub and the workflow runs the tests and container build there. The AWS release could **not** be run because my new AWS account was still in AWS account verification on 2026-12-12 (CloudShell refused to start), so no AWS resources were created. No cloud results are claimed.

## 9. Monitoring (`reports/monitoring_results.csv`, `monitoring_plot.png`)
- Rule declared before comparing: flag a feature if its mean shifts by more than 0.5 training SDs, or its missing rate changes by more than 5 percentage points.
- Batch A (the 300 held-out rows, without labels): no flags.
- Batch B (a **synthetic** shift: temperature +8 °C, plus 10% extra missing vibration values): flags on temperature (+0.70 SD) and vibration missingness (+9.6 points).
- Shift ≠ worse predictions. Performance can only be measured once true labels arrive.
- Plan: investigate the cause → retrain a challenger on new labeled data and compare it before promoting → roll back with a revert commit if a release misbehaves → retire if the inputs can't be trusted.

## 10. Limitations, sources, and assistance
- Simulation only; a single split; a fixed threshold with low recall; plain HTTP with no authentication on a temporary demo server.
- Course starter, overlay and reference code (`capstone/starter`, `deployment/student_overlay`, `deployment/reference`) are adapted. The course notes the lifecycle idea comes from the MIT-licensed project https://github.com/entbappy/US-Visa-Approval-Prediction. Data comes from the course package.
- I used Claude (Anthropic) to help write the code and explanations. I ran the training, notebook and tests and checked the outputs.
