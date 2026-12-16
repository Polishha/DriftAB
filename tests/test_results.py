from pathlib import Path
import pytest
from tools.verify_results import verify


def test_published_results():
    verify(Path(__file__).resolve().parents[1] / "results")


def test_dag_edges():
    pytest.importorskip("airflow")
    from dags.drift_ab import dag
    assert dag.catchup is False and dag.max_active_runs == 1
    assert dag.schedule_interval == "@daily"
    tasks = ["check_drift", "train_pycaret", "validate_and_stage", "flask_ab", "analyze_and_decide"]
    for first, second in zip(tasks, tasks[1:]):
        assert dag.get_task(first).downstream_task_ids == {second}
