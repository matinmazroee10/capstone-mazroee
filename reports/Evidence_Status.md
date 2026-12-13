# Evidence status — Matin Mazroee capstone

Model version `capstone-mazroee-1.0.0` · Python 3.12 · scikit-learn 1.8.0 · dataset SHA-256 in `artifacts/metadata.json`.
**AWS could not be used:** my new AWS account was still in AWS account verification on 2026-12-12 (CloudShell: "Your account verification is in progress. This may take up to two days"). So no AWS resources were created and the AWS rows below are marked **Not done**. Nothing was made up. See README → "AWS access problem".

| Evidence | Status and result | File/output |
|---|---|---|
| Clean notebook run | Done. Restarted and ran top to bottom with no errors | `analysis.ipynb` |
| Training and fresh-process reload | Done. `python -m src.train`; a new process reproduces the expected prediction | `reports/training_run.txt`, `expected_prediction.json` |
| Local API tests and dashboard | Done. TestClient checks plus a real local HTTP smoke check: PASS | `analysis.ipynb` §6, `reports/local_http_checks.txt`, `reports/dashboard_local_screenshot.png` |
| Automated local test gate | Done. 16 tests OK | `reports/local_checks.txt` |
| Source history (GitHub) | Done. https://github.com/matinmazroee10/capstone-mazroee (several commits with clear messages) | `reports/aws/` |
| Container build/run in CI | GitHub Actions runs the tests, builds the image and smoke-tests the container (see screenshot) | `reports/aws/` |
| Failed check that blocked deployment | Done. PR #1 (branch `failing-check-demo`) changed a test to expect 1201 rows → "Run application contracts" FAILED (1200 != 1201); build, container and all AWS steps were skipped. PR closed without merging | `reports/aws/` |
| Successful release (ECR tag, S3 prefix, EC2) | **Not done**: AWS account still in verification, so `aws_setup.py` could not run | `reports/aws/` |
| Public AWS requests | **Not done** (no deployment). The same requests were checked locally: `reports/local_http_checks.txt` | `reports/aws/` |
| Update showing a new release identity | **Not done** on AWS (no deployment) | `reports/aws/` |
| Teardown | Not needed: no AWS resources were ever created | `reports/aws/` |
| Video | Done. `Capstone_Walkthrough.mp4` (11 min 34 s): repo and commits, notebook, local dashboard, local /predict 200 and 422, GitHub Actions steps, failed PR check, monitoring plan. AWS parts not shown (account verification) | project root |

Local TestClient and localhost tests check how the application behaves. They don't prove network, TLS, uptime or cloud behavior.
