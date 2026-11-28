# MP110 — PG Room Rent (G187)

Stage 2 MLOps tracking, cleaning, and training are preserved in this repository. Stage 3 adds the FastAPI service, Docker packaging, CI, Kubernetes manifests, drift analysis, retraining, promotion, and holdout prediction.

## Model loading

The production API loads `models:/pg-rent-g187@champion` through MLflow SQLite tracking:

```text
MLFLOW_TRACKING_URI=sqlite:///mlflow.db
MLFLOW_MODEL_URI=models:/pg-rent-g187@champion
```

The Docker image packages `mlflow.db` and `mlruns/` together. MLflow local artifact URIs must remain relative/container-mapped so the database and artifact tree are resolved consistently.

## Run the API locally

```bash
PYTHONPATH=src .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Health:

```bash
curl http://localhost:8000/health
```

Prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"distance_to_campus_km":5.0,"room_area_sqft":300,"sharing":2,"meals_per_day":2,"building_age_yr":10,"wifi_mbps":100,"furnishing":"semi","locality":"Sector East"}'
```

## Tests and quality

```bash
PYTHONPATH=src .venv/bin/python -m pytest -v
.venv/bin/ruff check app src tests
.venv/bin/ruff format --check app src tests
```

## Docker

```bash
docker build -t mp110-api:1.0 .
docker run --rm -p 8000:8000 mp110-api:1.0
```

The Dockerfile uses Python 3.12 slim, a non-root user, the project virtual dependencies, port 8000, and packaged MLflow artifacts.

## Kubernetes

No Kubernetes cluster is configured in this workspace, so deployment is not claimed as successful. Validate or deploy with:

```bash
kubectl apply --dry-run=client --validate=false -f k8s/deployment.yaml -f k8s/service.yaml
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl get pods,svc
```

The Deployment uses `mp110-api`, 2 replicas, port 8000, and `/health` readiness/liveness probes. The Service `mp110-svc` exposes port 80 to target port 8000.

## Monitoring and retraining

`src/pg_rent/monitoring.py` calculates PSI for the six numeric features using exactly 10 equal-width bins spanning the cleaned training reference range. Values below/above that range are retained in the first/last bucket. Missing values are excluded, and a 0.5 pseudo-count per bucket is used before normalization to avoid zero-proportion logarithms. PSI bands are `low` (<0.10), `moderate` (0.10 to <0.25), and `high` (>=0.25).

For locality MAE and model comparison, the script loads immutable registry version 1 as v1. It sorts `later.csv` by date and record ID, uses the first 70% (210 records for this dataset) with cleaned train (1,000 records) for v2 training, and evaluates both models on the same last 30% (90 records). Preprocessing is fit on this combined training partition only. V2 is registered regardless of outcome, but `champion` moves to v2 only when its evaluation MAE is at least 15% lower; otherwise the alias is explicitly kept on v1.

`clean_data(..., correct_train_unit_mixup=False)` is used for later and holdout data because those files already record building age in years. The factor-12 correction applies only to original training data.

Run it with:

```bash
PYTHONPATH=src .venv/bin/python -m pg_rent.monitoring
```

Outputs:

- `reports/psi_results.csv`
- `reports/locality_mae.csv`
- `reports/model_comparison.csv`
- `reports/stage4_report.md`
- `predictions/holdout_predictions.csv`

The command logs a `v2-chronological-retrain` run to the configured SQLite MLflow experiment, registers the resulting pipeline as a new model version, applies the promotion threshold, records measured values in `findings.yaml`, and predicts every holdout record with the model resolved from the current `champion` alias.

Verified on the current project data: `room_area_sqft` had the highest PSI (2.501566); Market Side had the highest v1 locality MAE (₹8,764.871491). The chronological partition was 210 later rows for training and 90 for evaluation. V1 MAE was ₹5,273.110859 and v2 MAE was ₹1,957.277682, an absolute reduction of ₹3,315.833178 and relative improvement of 62.8819%. V2 passed the 15% rule and is registered as version 3 (versions 1 and 2 were already present); `champion` points to version 3. The 250-row holdout output was checked for matching IDs and finite predictions.

## MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
