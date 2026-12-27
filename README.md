# Self-Healing MLOps Pipeline with Data Drift Detection & Human-in-the-Loop (HITL)

An end-to-end, containerized **auto-retraining ML pipeline** for customer churn prediction. The system continuously monitors live production inference traffic for **covariate data drift** (`Evidently AI`) and **concept drift** (live HITL label accuracy), routes low-confidence predictions to a **Human-in-the-Loop (HITL)** labeling queue, trains and evaluates a `@challenger` XGBoost model with leak-free sample weighting against the live `@champion` on the same held-out test split, pauses for human deployment approval in **Prefect 3** with Markdown evaluation artifacts, and hot-reloads the promoted model into **FastAPI** with **zero downtime**.

---

## Architecture

```mermaid
flowchart LR
    Client([Customer Traffic]) -->|POST /predict or /predict-batch| API[FastAPI Inference Service :8001]
    API -->|Logs Features & Predictions| PG[(PostgreSQL :5432)]
    API -->|Uncertain Scores 0.35-0.65| Queue[HITL Review Queue]
    UI[Streamlit Control Plane :8501] -->|Label Queue / Monitor / Rollback| API

    Prefect[Prefect 3 Orchestrator :4200] -->|Post-Promotion Watermark Logs| Drift[Evidently Data & HITL Concept Drift]
    PG -->|New Logs & HITL Ground Truth| Drift
    Drift -->|Data OR Concept Drift| Train[Leak-Free Train & Shared-Split Gate]
    Train -->|Log Metrics & Registry| MLflow[MLflow Model Registry :5000]
    Train -->|Store .skops Artifacts| MinIO[(MinIO S3 Bucket :9001)]
    Train -->|Markdown Artifact + pause_flow_run| Approval([Human Approval in Prefect UI])
    Approval -->|Approved -> Promote @champion + Advance Watermark| MLflow
    Approval -->|POST /reload-model| API
```

---

## Key Engineering Features

* **Watermark-Aware Covariate & Concept Drift Monitoring:** Evaluates post-promotion inference logs against `reference_data.csv` using `Evidently AI` (`DataDriftPreset` with per-feature `ValueDrift` scores), plus monitors live accuracy on HITL-verified labels (`concept_drift`). A persistent PostgreSQL `pipeline_state` watermark prevents re-evaluating already-healed traffic.
* **Dual Human-in-the-Loop (HITL) Checkpoints:**
  1. **Active Uncertainty Sampling & Labeling UI:** Predictions with probabilities between `0.35` and `0.65` are flagged (`needs_review=True`) for human ground-truth labeling via the Streamlit dashboard (`:8501`) or FastAPI endpoints (`GET /review-queue`, `POST /review/{log_id}`).
  2. **Deployment Approval Gate with Rich Artifacts:** Uses Prefect 3's `pause_flow_run` alongside a `create_markdown_artifact` report showing per-feature drift breakdown and `@challenger` vs. `@champion` evaluation metrics.
* **Leak-Free Sample Weighting & Apples-to-Apples Quality Gate (`MLflow`):** Applies `sample_weight` exclusively during training (preventing duplicate row leakage into `X_test`) and evaluates both `@challenger` and live `@champion` on the exact same held-out test split before allowing promotion.
* **Thread-Safe Hot-Reload & Validated Rollback (`FastAPI`):** Atomically swaps the in-memory `@champion` model under an `RLock` via `POST /reload-model`, and pre-validates/pre-loads target versions before reassigning `@champion` in `POST /rollback-model`.
* **Interactive Streamlit Control Plane (`:8501`):** Provides live KPIs, one-click HITL queue labeling, per-feature drift charts, MLflow version comparison & rollback, and an interactive prediction playground.

---

## Tech Stack

| Layer | Technology | Port |
| :--- | :--- | :--- |
| **Inference API & Control Plane** | FastAPI, Uvicorn, Pydantic v2 | `8001` |
| **Operations & HITL Dashboard** | Streamlit | `8501` |
| **Workflow Orchestration** | Prefect 3 (`prefect-server` + `prefect-worker`) | `4200` |
| **Experiment Tracking & Registry** | MLflow 3 (`@champion` / `@challenger` aliases) | `5000` |
| **Drift Detection** | Evidently AI (`DataDriftPreset` + concept accuracy) | — |
| **Relational Telemetry & Watermarks** | PostgreSQL 15 + SQLAlchemy | `5432` |
| **Object Storage (S3)** | MinIO | `9000` (API) / `9001` (UI) |
| **Packaging & Containers** | `uv`, Docker, Docker Compose | — |

---

## API Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Service health and loaded `@champion` model metadata |
| `POST /predict` / `POST /predict-batch` | Single & batch churn predictions with telemetry logging |
| `GET /review-queue` | Paginated uncertain predictions with accurate `pending_count` |
| `POST /review/{log_id}` | Submit verified human ground-truth label (`0` or `1`) |
| `GET /drift/status` / `POST /drift/check` | View drift history & trigger on-demand drift diagnostics |
| `GET /models` | List MLflow model versions, aliases, and evaluation metrics |
| `POST /reload-model` / `POST /rollback-model` | Atomic zero-downtime hot-reload and validated version rollback |
| `GET /metrics/summary` | Operational KPIs (predictions, uncertainty rate, HITL accuracy) |

---

## Quickstart

### 1. Configure Environment & Start the Stack
```bash
cp .env.example .env
make up
make ps
```

### 2. Train Baseline `@champion` (`v1`) & Load into FastAPI
```bash
make train
make reload
make health
```

### 3. Simulate Traffic, Label HITL Queue & Inject Drift
```bash
# Send baseline traffic
make traffic

# Inject synthetic covariate shift (high-cost month-to-month fiber cohort)
make drift

# Or simulate concept drift with automatic HITL labels
make concept-drift

# Verify drift detection locally
make check-drift
```

Open the **Streamlit Dashboard** at `http://localhost:8501` to inspect telemetry, label uncertain predictions, view per-feature drift charts, or roll back model versions.

### 4. Trigger Self-Healing & HITL Approval
1. Open the **Prefect UI** at `http://localhost:4200` → **Deployments** → `drift-monitor-deployment` → **Run → Quick Run**.
2. Inspect the attached Markdown artifact (`challenger-v*-evaluation`) and click **Resume** on the paused run to approve promotion.
3. Verify the newly promoted `@champion` version in **MLflow** (`http://localhost:5000`), **Streamlit** (`http://localhost:8501`), and **FastAPI** (`http://localhost:8001/health`).

---

## Project Structure

```text
├── docker/
│   ├── Dockerfile.api          # Unified Python 3.11 + uv image for API, Prefect & Dashboard
│   └── init-db.sql             # Initializes separate mlops_db and mlflow_db databases
├── flows/
│   └── retrain_flow.py         # Prefect 3 drift monitor, Markdown artifacts & HITL gate
├── src/
│   ├── app.py                  # FastAPI inference, HITL queue, drift & registry endpoints
│   ├── config.py               # Environment config, feature schema & drift/gate thresholds
│   ├── dashboard.py            # Streamlit HITL labeling, drift & model registry control plane
│   ├── db.py                   # Shared SQLAlchemy models, migrations & drift watermarks
│   ├── drift.py                # Evidently covariate drift + HITL concept drift evaluator
│   ├── simulate_traffic.py     # Normal, covariate-drift & concept-drift traffic generator
│   └── train.py                # Validation, leak-free HITL weighting & Champion/Challenger gate
├── tests/                      # Automated API, drift, training & flow tests
├── docker-compose.yml          # Multi-service orchestration
├── makefile                    # Automation shortcuts
└── pyproject.toml              # uv dependency specification
```
