#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DRIFT_HOME="${DRIFT_HOME:-$PWD/.runtime}"
export AIRFLOW_HOME="${AIRFLOW_HOME:-$PWD/.airflow}"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export DRIFT_PROJECT="$PWD"
export DRIFT_PYTHON="$(command -v python)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f "$DRIFT_HOME/routing.json" ]]; then
    echo "Уже есть эксперимент. Задайте свободный DRIFT_HOME, например DRIFT_HOME=.runtime/run2" >&2
    exit 1
fi
airflow db migrate
python -m pipeline.cli init --shift 0
airflow dags test drift_ab 2026-01-01
python -m pipeline.cli init --shift 1
airflow dags test drift_ab 2026-01-02
python tools/check_dag.py
python -m pipeline.cli status
