"""Выгрузка статусов двух демонстрационных запусков из локальной базы Airflow."""
import csv
import os
from pathlib import Path
import sqlite3

home = Path(os.environ["AIRFLOW_HOME"])
folder = Path(os.environ["DRIFT_HOME"]) / "export"
tasks = ["check_drift", "train_pycaret", "validate_and_stage", "flask_ab", "analyze_and_decide"]
with sqlite3.connect(home / "airflow.db") as db:
    with (folder / "airflow_tasks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "run_id", "task_id", "state"])
        for i, scenario in enumerate(["control", "shift"], 1):
            run = f"manual__2026-01-0{i}T00:00:00+00:00"
            states = dict(db.execute("SELECT task_id,state FROM task_instance "
                                     "WHERE dag_id='drift_ab' AND run_id=?", (run,)))
            for task in tasks:
                expected = "skipped" if i == 1 and task != "check_drift" else "success"
                assert states[task] == expected, (task, states.get(task), expected)
                writer.writerow([scenario, run, task, states[task]])
print("Airflow подтвердил обе ветки DAG")
