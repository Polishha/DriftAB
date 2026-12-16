"""Ежедневный DAG. Для первого запуска выполните python -m pipeline.cli init."""
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys

import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator

ROOT = Path(os.environ.get("DRIFT_PROJECT", Path(__file__).resolve().parents[1]))


def step(command):
    # Изолируем состояние PyCaret и MLflow от процесса Airflow.
    python = os.environ.get("DRIFT_PYTHON", sys.executable)
    proc = subprocess.run([python, "-m", "pipeline.cli", command], cwd=ROOT, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(proc.stdout, flush=True)
    proc.check_returncode()
    if command in ("monitor", "stage"):
        last = proc.stdout.strip().splitlines()[-1]
        if last not in {"CONTINUE=0", "CONTINUE=1"}:
            raise RuntimeError("Не получено решение от шага " + command)
        return last == "CONTINUE=1"
    return True


with DAG(dag_id="drift_ab", start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
         schedule="@daily", catchup=False, max_active_runs=1,
         default_args={"retries": 0, "execution_timeout": timedelta(minutes=20)},
         tags=["digits", "mlops"]) as dag:
    drift = ShortCircuitOperator(task_id="check_drift", python_callable=step,
                                 op_args=["monitor"])
    train = PythonOperator(task_id="train_pycaret", python_callable=step, op_args=["train"])
    stage = ShortCircuitOperator(task_id="validate_and_stage", python_callable=step,
                                 op_args=["stage"])
    replay = PythonOperator(task_id="flask_ab", python_callable=step, op_args=["replay"])
    decide = PythonOperator(task_id="analyze_and_decide", python_callable=step,
                            op_args=["analyze"])
    drift >> train >> stage >> replay >> decide
