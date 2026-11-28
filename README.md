# MP110 — PG Room Rent (Bhopal)

SCSE3040 MLOps mini project: an end-to-end MLOps pipeline that predicts a fair monthly rent (`rent_rs`, ₹/month) for PG rooms listed with the (fictional) **Bhopal Student Housing Board**. This is a regression problem, evaluated with **MAE**.

## Group

| | |
|---|---|
| **Group ID** | G187 |
| **Problem ID** | MP110 — PG Room Rent (Bhopal) |
| **Faculty** | Richa Sharma |
| **Batch** | 87 |

| Enrolment No. | Member |
|---|---|
| S24CSEU2325 | Mahak |
| S24CSEU2327 | Harshit Dhaundiyal |
| S24CSEU2333 | Shashank Mishra |
| S24CSEU2321 | Himanshu Kumar Mehta|

## Repository layout

```text
README.md                      this file
GROUP.md / PROBLEM.md          group details and problem statement
STUDENT_HANDBOOK.md            course rules and marking scheme
requirements.txt               pinned dependencies
params.yaml                    paths, split, MLflow, monitoring and model settings
src/pg_rent/                   Python package
  config.py                    loads params.yaml (yaml.safe_load)
  data_audit.py                detects the seven data problems
  cleaning.py                  cleans train / later / holdout data
  preprocessing.py             feature pipeline
  training.py                  v1 training with MLflow tracking and registry
  monitoring.py                PSI, locality MAE, v2 retrain, promotion, holdout prediction
app/                           FastAPI service (main.py, schemas.py, model_loader.py, logging_config.py)
tests/                         pytest suite (includes FastAPI TestClient tests)
data/train.csv.dvc             DVC pointer to the raw training data
data/later.csv.dvc             DVC pointer to the later (drift) data
data/holdout_features.csv      holdout features (no target)
findings.yaml                  filled-in findings form
reports/                       audit, cleaning, PSI, locality MAE, model comparison, stage 4 report
predictions/holdout_predictions.csv   champion predictions (record_id,prediction)
Dockerfile, .dockerignore      container image
scripts/start_api.py           container entrypoint (fixes MLflow artifact paths, starts uvicorn)
.github/workflows/ci.yaml      GitHub Actions: pytest + ruff on every push
k8s/deployment.yaml, k8s/service.yaml   Kubernetes manifests
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
dvc pull                           # fetches data/train.csv and data/later.csv
```

The CSVs are tracked with DVC and are not committed to git. Never open `train.csv` in Excel and save it, because that changes its SHA-256 hash.

## Pipeline

All commands run from the repository root with `PYTHONPATH=src`.

### 1. Data audit (the seven data problems)

```bash
PYTHONPATH=src python -m pg_rent.data_audit
```

This checks `train.csv` for each of the handbook's seven problem types: leaking column, unit mix-up, sentinel value, duplicate rows, stuck sensor, target typos and spelling variants. It writes `reports/data_audit_report.txt` and `reports/data_audit_results.json`. The confirmed answers are in `findings.yaml`.

### 2. Cleaning

`src/pg_rent/cleaning.py` fixes the problems the audit found. `clean_data(..., correct_train_unit_mixup=False)` is used for `later.csv` and the holdout file, because those already record building age in years. The factor-12 (years → months) correction applies only to the original training data. Cleaning runs as part of training (step 3), which writes a summary to `reports/cleaning_report.txt`.

### 3. Training v1 with MLflow

```bash
PYTHONPATH=src python -m pg_rent.training
```

This trains the candidate models defined in `params.yaml` (`random_forest_200`, `random_forest_300`, `extra_trees_300`) and tracks every run in the experiment `pg-rent-stage2-g187`. Tracking uses SQLite (`sqlite:///mlflow.db`). Every run logs `data_sha256`, the SHA-256 of the original `train.csv`, together with an MAE metric. The best model is registered as `pg-rent-g187` and given the `champion` alias.

View the runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Monitoring, retraining and holdout prediction

```bash
PYTHONPATH=src python -m pg_rent.monitoring
```

- **PSI.** Computed for the six numeric features using exactly 10 equal-width bins over the cleaned training range. Out-of-range values go into the first or last bin, missing values are excluded, and a 0.5 pseudo-count per bin prevents zero-proportion logarithms. Bands: `low` (<0.10), `moderate` (0.10 to <0.25), `high` (≥0.25).
- **Locality MAE.** Registry version 1 (v1) is scored on `later.csv` separately for each `locality`.
- **v2 retrain.** `later.csv` is sorted by date and record ID. v2 is trained on cleaned train (1,000 rows) plus the first 70% of later (210 rows). Preprocessing is fit on this combined training set only. v1 and v2 are both evaluated on the last 30% (90 rows).
- **Promotion rule.** v2 is always registered. `champion` moves to v2 only if its MAE is at least 15% lower than v1's; otherwise the alias stays on v1.
- **Holdout.** Every row of `data/holdout_features.csv` is predicted with the current `@champion`.

Outputs:

- `reports/psi_results.csv`
- `reports/locality_mae.csv`
- `reports/model_comparison.csv`
- `reports/stage4_report.md`
- `predictions/holdout_predictions.csv`
- measured values written to `findings.yaml`

#### Results

| Item | Result |
|---|---|
| Most drifted column | `room_area_sqft` (PSI 2.501566, high) |
| Worst-served locality (v1) | Market Side (MAE ₹8,764.87) |
| v1 MAE on last 30% of later | ₹5,273.11 |
| v2 MAE on last 30% of later | ₹1,957.28 |
| Improvement | ₹3,315.83 (62.88% lower) |
| Decision | **Promote v2.** It passes the 15% rule. |
| Champion | `pg-rent-g187` version 3 (versions 1 and 2 already existed) |
| Holdout | 250 rows; IDs match the input and all predictions are finite |

## Prediction service (FastAPI)

The API loads `models:/pg-rent-g187@champion` from MLflow:

```text
MLFLOW_TRACKING_URI=sqlite:///mlflow.db
MLFLOW_MODEL_URI=models:/pg-rent-g187@champion
```

Run locally:

```bash
PYTHONPATH=src python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Description |
|---|---|
| `GET /health` | returns `{"status": "ok"}` |
| `POST /predict` | returns `{"prediction": <rent in ₹/month>}` |

The request body takes exactly eight fields: `distance_to_campus_km`, `room_area_sqft`, `sharing`, `meals_per_day`, `building_age_yr`, `wifi_mbps`, `furnishing`, `locality`. Extra fields are rejected. The client's two rules are enforced in the pydantic schema ([app/schemas.py](app/schemas.py)), so violating requests get **422** and never reach the model:

1. `room_area_sqft` must be ≤ 650.
2. `building_age_yr` must be ≥ 0.

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"distance_to_campus_km":5.0,"room_area_sqft":300,"sharing":2,"meals_per_day":2,"building_age_yr":10,"wifi_mbps":100,"furnishing":"semi","locality":"Sector East"}'
```

**Logging.** The service writes one JSON log line per prediction to stdout ([app/logging_config.py](app/logging_config.py)). No personal data is logged.

## Tests and code quality

```bash
PYTHONPATH=.:src pytest -v
ruff check src app tests
ruff format --check src app tests
```

The tests build their own small data inside each test, so they don't need the DVC-tracked CSVs. `tests/test_api.py` uses FastAPI's `TestClient`.

## Docker

```bash
docker build -t mp110-api:1.0 .
docker run --rm -p 8000:8000 mp110-api:1.0
```

The image is built on `python:3.12-slim` and runs as a non-root user. It installs `requirements.txt` before copying the code and exposes port 8000. It packages `mlflow.db` and `mlruns/` together. At startup, `scripts/start_api.py` rewrites the MLflow artifact paths to `/app/mlruns` and then starts uvicorn.

## CI (GitHub Actions)

[.github/workflows/ci.yaml](.github/workflows/ci.yaml) runs on every `push` and `pull_request`. It sets up Python 3.12, installs `requirements.txt`, runs `pytest`, then runs the `ruff` lint and format checks.

## Kubernetes

| Item | Value |
|---|---|
| Deployment | `mp110-api` |
| Service | `mp110-svc` |
| Image | `mp110-api:1.0` |
| Replicas | 2 |
| Container port | 8000 |
| Service port | 80 → 8000 |
| Probes | readiness and liveness on `/health`; liveness waits longer |

```bash
kubectl apply --dry-run=client --validate=false -f k8s/deployment.yaml -f k8s/service.yaml
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl get pods,svc
```

The manifests have been validated with a client-side dry run. They have not been deployed to a live cluster.
