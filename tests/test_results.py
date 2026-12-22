import json
from pathlib import Path
import pytest
from tools.verify_results import verify
from tools.compare_runs import compare


def test_published_results():
    root = Path(__file__).resolve().parents[1] / "results"
    verify(root)
    verify(root / "replay")
    expected = json.loads((root / "reproduction.json").read_text())
    assert compare(root, root / "replay") == expected


def test_dag_edges():
    pytest.importorskip("airflow")
    from dags.drift_ab import dag
    from airflow.sensors.python import PythonSensor
    assert isinstance(dag.get_task("check_drift"), PythonSensor)
    assert dag.catchup is False and dag.max_active_runs == 1
    assert dag.schedule_interval == "@daily"
    tasks = ["check_drift", "train_pycaret", "validate_and_stage", "flask_ab", "analyze_and_decide"]
    for first, second in zip(tasks, tasks[1:]):
        assert dag.get_task(first).downstream_task_ids == {second}


def test_reference_diagnostics():
    from pipeline.diagnostics import paired_check
    root = Path(__file__).resolve().parents[1]
    expected = json.loads((root / "results/paired_check.json").read_text())
    actual = paired_check(root / "models/best_model.pkl")
    assert actual == expected
    for g in ("A", "B"):
        r = actual[g]
        assert r["shifted"]["correct"] - r["original"]["correct"] == (
            r["wrong_to_right"] - r["right_to_wrong"])
