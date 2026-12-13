# Evidence status — Matin Mazroee capstone

Model version `capstone-mazroee-1.0.0` · Python 3.12 · scikit-learn 1.8.0 · dataset SHA-256 in `artifacts/metadata.json`.
Lines marked **TO FILL** must be filled in from the real GitHub/AWS run. Don't fill them in until that run has actually happened.

| Evidence | Status and result | File/output |
|---|---|---|
| Clean notebook run | Done. Restarted and ran top to bottom with no errors | `analysis.ipynb` |
| Training and fresh-process reload | Done. `python -m src.train`; a new process reproduces the expected prediction | `reports/training_run.txt`, `expected_prediction.json` |
| Local API tests and dashboard | Done. TestClient checks plus a real local HTTP smoke check: PASS | `analysis.ipynb` §6, `reports/local_http_checks.txt`, `reports/dashboard_local_screenshot.png` |
| Automated local test gate | Done. 16 tests OK | `reports/local_checks.txt` |
| Source history (GitHub) | **TO FILL**: repository URL + commit list screenshot | `reports/aws/` |
| Container build/run in CI | **TO FILL**: the "Build" and "Test the running container" steps passed | `reports/aws/` |
| Failed check that blocked deployment | **TO FILL**: PR with a failing test; deploy steps skipped | `reports/aws/` |
| Successful release (ECR tag, S3 prefix, EC2) | **TO FILL**: commit SHA, image tag, S3 `releases/<SHA>/`, SSM command | `reports/aws/` |
| Public AWS requests | **TO FILL**: GET /health, /release, /dashboard, POST /predict (200) and an invalid request (422) | `reports/aws/` |
| Update showing a new release identity | **TO FILL**: second commit; `/release` shows the new SHA | `reports/aws/` |
| Teardown | **TO FILL**: `teardown_report.json` + console checks | `reports/aws/` |
| Video | **TO FILL**: `Capstone_Walkthrough.mp4` or `VIDEO_LINK.txt` | project root |

Local TestClient and localhost tests check how the application behaves. They don't prove network, TLS, uptime or cloud behavior.
