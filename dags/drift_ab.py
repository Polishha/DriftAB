"""Ежедневный DAG. Для первого запуска выполните python -m pipeline.cli init."""
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys

import pendulum
from airflow import DAG
from airflow.exceptions import AirflowSkipException
from airflow.sensors.python import PythonSensor
from airflow.sensors.base import PokeReturnValue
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


def check_batch():
    base = Path(os.environ.get("DRIFT_HOME", ".runtime"))
    if not base.is_absolute():
        base = ROOT / base
    required = ("reference.csv", "current.csv", "valid.csv", "ab.csv", "routing.json")
    if not all((base / name).is_file() for name in required):
        return False
    # Данные поступили. При отсутствии сдвига сенсор сразу завершает проверку.
    return PokeReturnValue(is_done=True, xcom_value=step("monitor"))


def train_if_needed(ti):
    if ti.xcom_pull(task_ids="check_drift") is not True:
        raise AirflowSkipException("Условие переобучения не выполнено")
    return step("train")


with DAG(dag_id="drift_ab", start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
         schedule="@daily", catchup=False, max_active_runs=1,
         default_args={"retries": 0, "execution_timeout": timedelta(minutes=20)},
         tags=["digits", "mlops"]) as dag:
    drift = PythonSensor(task_id="check_drift", python_callable=check_batch,
                         poke_interval=30, timeout=600, mode="poke")
    train = PythonOperator(task_id="train_pycaret", python_callable=train_if_needed)
    stage = ShortCircuitOperator(task_id="validate_and_stage", python_callable=step,
                                 op_args=["stage"])
    replay = PythonOperator(task_id="flask_ab", python_callable=step, op_args=["replay"])
    decide = PythonOperator(task_id="analyze_and_decide", python_callable=step,
                            op_args=["analyze"])
    drift >> train >> stage >> replay >> decide
