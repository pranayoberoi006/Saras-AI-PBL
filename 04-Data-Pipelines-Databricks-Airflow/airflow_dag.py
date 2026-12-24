"""
Apache Airflow DAG: Real-Time Data Intelligence Platform
========================================================
Orchestrates the Medallion ETL pipeline defined in `pipeline.py`:

    extract_live_api >> transform_to_silver >> load_star_schema
                     >> build_analytical_marts >> run_data_quality_checks

Deployment:
    Copy `airflow_dag.py` and `pipeline.py` into your `$AIRFLOW_HOME/dags/`
    directory, then enable the DAG `realtime_data_intelligence_platform`.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
except ImportError:
    DAG = None
    PythonOperator = None

from pipeline import (
    build_analytical_marts,
    extract_live_api,
    load_star_schema,
    run_data_quality_checks,
    transform_to_silver,
)


def _extract_task(**context) -> str:
    raw_path, _source = extract_live_api()
    return str(raw_path)


def _transform_task(**context) -> str:
    raw_path = Path(context["ti"].xcom_pull(task_ids="extract_live_api"))
    silver_path = transform_to_silver(raw_path)
    return str(silver_path)


def _load_task(**context) -> int:
    silver_path = Path(context["ti"].xcom_pull(task_ids="transform_to_silver"))
    return load_star_schema(silver_path)


def _marts_task(**context) -> dict:
    return {k: str(v) for k, v in build_analytical_marts().items()}


def _dq_task(**context) -> dict:
    return run_data_quality_checks()


default_args = {
    "owner": "pranay.oberoi",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}

if DAG is not None and PythonOperator is not None:
    with DAG(
        dag_id="realtime_data_intelligence_platform",
        description="End-to-end live API -> Bronze JSON -> Silver Pandas -> Gold SQLite Star Schema -> Analytical Marts",
        default_args=default_args,
        start_date=datetime(2026, 1, 1),
        schedule="@hourly",
        catchup=False,
        tags=["saras-ai", "medallion", "etl", "star-schema", "databricks-sim"],
    ) as dag:
        t_extract = PythonOperator(
            task_id="extract_live_api",
            python_callable=_extract_task,
        )
        t_transform = PythonOperator(
            task_id="transform_to_silver",
            python_callable=_transform_task,
        )
        t_load = PythonOperator(
            task_id="load_star_schema",
            python_callable=_load_task,
        )
        t_marts = PythonOperator(
            task_id="build_analytical_marts",
            python_callable=_marts_task,
        )
        t_dq = PythonOperator(
            task_id="run_data_quality_checks",
            python_callable=_dq_task,
        )

        t_extract >> t_transform >> t_load >> t_marts >> t_dq
else:
    dag = None
