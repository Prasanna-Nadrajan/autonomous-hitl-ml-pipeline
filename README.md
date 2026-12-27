# Self-Healing MLOps Pipeline with Data Drift Detection & Human-in-the-Loop (HITL)

An end-to-end, containerized **auto-retraining ML pipeline** for customer churn prediction. The system continuously monitors live production inference traffic for statistical data drift, routes low-confidence predictions to a **Human-in-the-Loop (HITL)** labeling queue, trains and evaluates a `@challenger` XGBoost model against the current `@champion`, pauses for human deployment approval in **Prefect 3**, and hot-reloads the promoted model into **FastAPI** with **zero downtime**.

---

## Architecture

```mermaid
flowchart LR
    Client([Customer Traffic]) -->|POST /predict| API[FastAPI Inference Service :8001]
    API -->|Logs Features & Predictions| PG[(PostgreSQL :5432)]
    API -->|Uncertain Scores 0.35-0.65| Queue[HITL Review Queue]
    Reviewer([Human Reviewer]) -->|POST /review/id| Queue
    Queue -->|Verified Ground Truth| PG

    Prefect[Prefect 3 Orchestrator :4200] -->|Every 15m / Quick Run| Drift[Evidently AI Drift Detector]
    PG -->|Last 200 Inference Rows| Drift
    Drift -->|Drift Share >= 0.50| Train[Train & Evaluate @challenger]
    Train -->|Log Metrics & Registry| MLflow[MLflow Model Registry :5000]
    Train -->|Store .skops Artifacts| MinIO[(MinIO S3 Bucket :9001)]
    Train -->|pause_flow_run Gate| Approval([Human Approval in Prefect UI])
    Approval -->|Approved -> Promote @champion| MLflow
    Approval -->|POST /reload-model| API
```

---

## Key Engineering Features

* **Continuous Drift Monitoring (`Evidently AI`):** Compares a 200-request sliding window of live production payloads in PostgreSQL against the training reference distribution (`reference_data.csv`), triggering retraining when ≥ 50% of features exhibit statistically significant drift.
* **Dual Human-in-the-Loop (HITL) Checkpoints:**
  1. **Active Uncertainty Sampling:** Predictions with probabilities between `0.35` and `0.65` are flagged (`needs_review=True`) for human ground-truth labeling via `GET /review-queue` and `POST /review/{log_id}` before being merged into retraining batches.
  2. **Deployment Approval Gate:** Uses Prefect 3's native `pause_flow_run` to halt promotion until a human operator reviews `@challenger` vs. `@champion` ROC-AUC metrics in the Prefect UI.
* **Champion-vs-Challenger Quality Gate (`MLflow`):** Validates data schema/integrity, trains an `XGBoost` + `scikit-learn` `ColumnTransformer` pipeline, registers it as `@challenger`, and blocks promotion if ROC-AUC regresses below the current `@champion`.
* **Zero-Downtime Hot-Reload & Rollback (`FastAPI`):** Atomically swaps the in-memory `@champion` model via `POST /reload-model` without restarting containers, and supports instant version rollback via `POST /rollback-model`.
* **S3-Compatible Artifact Storage (`MinIO`):** Stores serialized `.skops` model pipelines, environment lockfiles, and input schema examples outside the relational database.

---

## Tech Stack

| Layer | Technology | Port |
| :--- | :--- | :--- |
| **Inference API & HITL Queue** | FastAPI, Uvicorn, Pydantic | `8001` |
| **Workflow Orchestration** | Prefect 3 (`prefect-server` + `prefect-worker`) | `4200` |
| **Experiment Tracking & Registry** | MLflow 3 (`@champion` / `@challenger` aliases) | `5000` |
| **Drift Detection** | Evidently AI (`DataDriftPreset`) | — |
| **Relational Telemetry & Metadata** | PostgreSQL 15 + SQLAlchemy | `5432` |
| **Object Storage (S3)** | MinIO | `9000` (API) / `9001` (UI) |
| **Packaging & Containers** | `uv`, Docker, Docker Compose | — |

---

## Quickstart

### 1. Start the Infrastructure Stack
```bash
make up
make ps
```

### 2. Train Baseline `@champion` (`v1`) & Load into FastAPI
```bash
make train
make reload
make health
```

### 3. Simulate Normal Traffic & Inject Data Drift
```bash
# Send baseline traffic (no drift)
make traffic

# Inject synthetic covariate shift (high-cost month-to-month fiber cohort)
make drift

# Verify drift detection locally
make check-drift
```

### 4. Trigger Self-Healing & HITL Approval
1. Open the **Prefect UI** at `http://localhost:4200` → **Deployments** → `drift-monitor-deployment` → **Run → Quick Run**.
2. Inspect the paused run showing `@challenger` vs. `@champion` ROC-AUC metrics and click **Resume** to approve promotion.
3. Verify the newly promoted `@champion` version in **MLflow** (`http://localhost:5000`) and **FastAPI** (`http://localhost:8001/health`).

---

## Project Structure

```text
├── docker/
│   ├── Dockerfile.api          # Unified Python 3.11 + uv image for FastAPI & Prefect
│   └── init-db.sql             # Initializes separate mlops_db and mlflow_db databases
├── flows/
│   └── retrain_flow.py         # Prefect 3 drift monitor, HITL pause gate & reload flow
├── src/
│   ├── app.py                  # FastAPI /predict, /reload-model, /rollback-model & HITL endpoints
│   ├── config.py               # Environment config, database URIs & feature definitions
│   ├── drift.py                # Evidently AI statistical drift detector
│   ├── simulate_traffic.py     # Normal & drifted traffic generator
│   └── train.py                # Data validation, HITL merging & Champion/Challenger training
├── docker-compose.yml          # Multi-service orchestration (Postgres, MinIO, MLflow, API, Prefect)
├── makefile                    # Automation shortcuts
└── pyproject.toml              # uv dependency specification
```
