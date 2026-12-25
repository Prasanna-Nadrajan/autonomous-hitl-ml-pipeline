import sys
from datetime import datetime, timedelta
import requests
from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator

# Ensure /opt/airflow is on Python path so `src.*` imports work inside Airflow
if "/opt/airflow" not in sys.path:
    sys.path.insert(0, "/opt/airflow")

from src.drift import check_data_drift
from src.train import train_baseline


def trigger_api_reload():
    response = requests.post("http://api:8001/reload-model", timeout=15)
    response.raise_for_status()
    print(f"FastAPI reload response: {response.json()}")


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="telco_churn_self_healing",
    default_args=default_args,
    description="Monitors data drift and auto-retrains @champion model",
    schedule="*/15 * * * *",  # Runs every 15 minutes (can also be triggered manually)
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["mlops", "self-healing"],
) as dag:

    detect_drift_task = ShortCircuitOperator(
        task_id="check_data_drift",
        python_callable=check_data_drift,
        op_kwargs={"window_size": 200, "drift_share_threshold": 0.5},
    )

    retrain_model_task = PythonOperator(
        task_id="retrain_and_promote_champion",
        python_callable=train_baseline,
        op_kwargs={"promote_to_champion": True},
    )

    reload_api_task = PythonOperator(
        task_id="reload_fastapi_model",
        python_callable=trigger_api_reload,
    )

    detect_drift_task >> retrain_model_task >> reload_api_task
