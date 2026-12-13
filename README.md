# Capstone — Equipment "needs service" Classification System
**Matin Mazroee** · AIML 1013 · Fall 2026

Predicts whether a (fictional) machine **needs service** (class 1) from five sensor readings and its
machine type, serves the frozen model through a FastAPI app with a data dashboard, and delivers it to AWS
with GitHub Actions → Docker → ECR → S3 → EC2.

- **GitHub repository:** https://github.com/matinmazroee10/capstone-mazroee
- **Deployed URL:** none — **AWS deployment could not be done** (see "AWS access problem" below)
- **Release commit:** not deployed · **Model version:** `capstone-mazroee-1.0.0`

## Project layout
| Path | What it is |
|---|---|
| `analysis.ipynb` | executed notebook (framing, audit, EDA, CV, final test, service, release, monitoring) |
| `src/config.py` | settings: paths, columns, ranges, seed, threshold, version |
| `src/components.py` | validate, split, pipelines, candidates, CV comparison, evaluation, dashboard summary, monitoring |
| `src/pipelines.py` | `train_release()` (whole training run) and `predict_frame()` |
| `src/train.py` | entry point: `python -m src.train` |
| `src/service.py` | FastAPI app factory: `/health`, `/model-info`, `/predict`, `/dashboard` |
| `app.py` | serving entry point (adds `/release` = commit SHA) |
| `artifacts/model.joblib`, `artifacts/metadata.json` | frozen pipeline + release record |
| `data/capstone_default.csv` | course dataset (simulation, seed 926) |
| `tests/test_contract.py`, `run_checks.py` | 16 tests and the local gate |
| `example_request.json`, `expected_prediction.json` | smoke-test input and the DIRECT saved-model prediction |
| `smoke.py`, `deploy.py`, `Dockerfile`, `.dockerignore`, `.github/workflows/deploy.yml` | delivery files from the course overlay |
| `reports/` | Decision_Report.md, Evidence_Status.md, cv_results.csv, final_test.json, charts, monitoring, local checks |
| `reports/aws/` | real GitHub/AWS evidence (added after deployment) |

## Results
- Chosen by mean 3-fold training CV ROC-AUC: **logistic regression, C = 1** (0.809).
- Final test, 300 rows, used once: ROC-AUC 0.798, accuracy 0.840, precision 0.640, recall 0.291, F1 0.400 (TN 236, FP 9, FN 39, TP 16).
- Main limitation: low recall at a 0.50 threshold (39 machines that needed service were missed). The data is simulated.

## Local commands (Git Bash, from this folder, Python 3.12)
```bash
python -m venv .venv
source .venv/Scripts/activate                # Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.train                          # trains, tests once, saves artifacts + expected_prediction.json
python run_checks.py                         # 16 tests
python app.py                                # http://127.0.0.1:8000/dashboard  and  /docs   (Ctrl+C to stop)
python smoke.py http://127.0.0.1:8000        # in a 2nd terminal while app.py runs
```

## API
- `GET /health` → `{"status":"ok","model_loaded":true,"model_version":"capstone-mazroee-1.0.0"}`
- `GET /release` → `{"commit":"<git sha>"}`
- `GET /model-info` → features, units, class meanings, threshold, null policy, dataset hash, test metrics
- `GET /dashboard` → HTML: training statistics, temperature histogram, final-test metrics
- `POST /predict` with `example_request.json`:
  ```json
  {"temperature_c": 70.0, "vibration_mm_s": 3.0, "pressure_kpa": 270.0, "hours_since_service": 1000.0, "load_percent": 60.0, "machine_type": "pump"}
  ```
  → `{"prediction":0,"label":"routine","probability_needs_service":0.1178…,"threshold":0.5,"model_version":"capstone-mazroee-1.0.0"}`
  Every key is required; `null` is allowed. Wrong types, out-of-range values, NaN, unknown machine types and extra keys → **422**.

---

## AWS release steps (Matin does these — follow the course `deployment/Cloud_Deployment_Guide.md`)

**0. Before anything:** in the AWS Billing console, check that your plan and credits cover this. Don't
use a root access key. Plan one short session: deploy → capture evidence → record the video → tear down.

**1. GitHub repo**
1. Create a new **public** repository (for example `capstone-mazroee`) with the default branch `main`.
2. Upload the **contents** of this folder to its root. Include `src/`, `tests/`, `artifacts/`, `data/`, `reports/`, `app.py`, `Dockerfile`, `requirements.txt`, `smoke.py`, `deploy.py`, both JSON files, `run_checks.py`, `analysis.ipynb` and `README.md`. Do **not** upload `.venv`.
3. The hidden files don't show up in the upload picker. Create them with **Add file → Create new file**:
   - `.github/workflows/deploy.yml` (paste from this folder)
   - `.gitignore` and `.dockerignore` (paste from this folder)
4. Make several commits with clear messages, e.g. "Add training pipeline", "Add FastAPI service and tests", "Add AWS workflow". This is your commit history.
5. The first workflow run will fail at "Authenticate to AWS". That's expected, because AWS isn't set up yet.

**2. AWS lab (CloudShell)**
1. Open AWS CloudShell in your region. Use **Actions → Upload file** to upload `aws_setup.py` and `aws_teardown.py` from the course package's `deployment/` folder.
2. Run `python3 aws_setup.py`. Enter the region, your GitHub owner/repo and `t3.micro`, then type `CREATE`.
3. Download `aws_lab_resources.json` and `github_variables.json`. **Don't** put them in the repo.
4. Wait until the EC2 status checks pass and Systems Manager shows the instance as **Online**.

**3. Connect GitHub to AWS**
1. In the repo, go to **Settings → Secrets and variables → Actions → Variables** and add the six values from `github_variables.json`: `AWS_REGION`, `AWS_ROLE_ARN`, `ECR_REPOSITORY`, `MODEL_BUCKET`, `EC2_INSTANCE_ID`, `SERVICE_URL`.
2. Go to **Actions → Test container and deploy to AWS → Run workflow** on `main`. Wait for it to go green.

**4. Save evidence in `reports/aws/`** (screenshots or saved text)
- The green workflow run with every step expanded: tests, build, container test, ECR push, S3 copy, deploy, public checks.
- The ECR image tag (= commit SHA), the S3 path `releases/<SHA>/model.joblib`, and the EC2 instance.
- In a browser: `SERVICE_URL/health`, `/release`, `/dashboard` (screenshot). In `SERVICE_URL/docs`, POST `/predict` with `example_request.json` → 200, then remove `temperature_c` → 422.
- **Failed check:** create a branch, change a test so it fails (e.g. expect 1201 rows), and open a pull request. Screenshot the red check and note that the AWS steps were skipped. Close the PR **without merging**.
- **Update:** make a harmless change on `main` (e.g. a README line). The workflow runs again, and `/release` now shows the new SHA. Screenshot it.

**5. Record the video (10–15 min) BEFORE teardown.** Cover the problem and users, the data and training-only EDA, model selection and the test results (`analysis.ipynb`), the code layout, the AWS dashboard, GET /health and POST /predict on the public URL, an invalid request, the GitHub Actions run, the ECR tag, the S3 prefix, EC2 and `/release`, the failed PR check, the update, and the monitoring/rollback plan (Decision Report §9). Save it as `Capstone_Walkthrough.mp4`, or put the link in `VIDEO_LINK.txt`.

**6. Teardown:** in CloudShell run `python3 aws_teardown.py`, type the lab identity, and download `teardown_report.json` into `reports/aws/`. Check that EC2, EBS volumes, ECR and S3 are empty. Disable the workflow in GitHub.

**7. Fill in** the TO FILL lines at the top of this README and in `reports/Evidence_Status.md`. Zip everything **except** `.venv` as **`Capstone_MazroeeMatin.zip`** and upload it.

## AWS access problem (what actually happened)
On 2026-12-12 I set up the GitHub repository and pushed the project (the GitHub Actions workflow runs the
tests and builds/tests the Docker container on GitHub). I then tried to start the AWS part. My AWS account
is new (Free plan, $100 credits, $0 used), and when I opened **AWS CloudShell** in us-east-2 it showed:
"Unable to create the environment. Your account verification is in progress. This may take up to two days
for new accounts." Because of this I **could not run `aws_setup.py`**, so no EC2, ECR, S3 or IAM resources
were created, nothing was deployed, and there was nothing to tear down or pay for. The workflow's AWS steps
("Authenticate to AWS" and later) fail or are skipped because the AWS variables don't exist. I did **not**
make up any AWS results. Screenshot of the error: `reports/aws/aws_account_verification_error.png`.
Everything up to the AWS steps is finished and tested locally (16 tests, local HTTP checks, dashboard).
If the account finishes verification, the steps below are ready to run unchanged.

## Limitations
Simulated data (not real equipment). One random split. The 0.50 threshold gives low recall. The demo
server uses plain HTTP with no login and should only receive fictional data.

## Attribution and AI use
The starter, overlay and reference code and the data come from the AIML 1013 course package. The course
notes the lifecycle idea comes from the MIT-licensed project https://github.com/entbappy/US-Visa-Approval-Prediction.
I used Claude (Anthropic) to help write the code and explanations. I ran the training, notebook and tests myself.
No credentials or private data are included.
