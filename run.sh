#!/usr/bin/env bash
# Локальная демонстрация без учётных записей и сетевых сервисов.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    if command -v uv >/dev/null; then
        uv venv --seed --python 3.11 .venv
    else
        python3.11 -m venv .venv
    fi
fi
source .venv/bin/activate
python -c 'import sys; assert sys.version_info[:2]==(3,11), "Требуется Python 3.11"'
if command -v uv >/dev/null; then
    uv pip install -r requirements.txt -r requirements-airflow.txt
else
    python -m pip install -r requirements.txt -r requirements-airflow.txt
fi
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export DRIFT_HOME="${DRIFT_HOME:-$PWD/.runtime}"
if [[ -f "$DRIFT_HOME/routing.json" ]]; then
    export DRIFT_HOME="$DRIFT_HOME/runs/$(date +%Y%m%d-%H%M%S)"
fi
python -m pytest -q
bash tools/airflow_demo.sh
python tools/verify_results.py "$DRIFT_HOME/export"
echo "Результаты текущего запуска: $DRIFT_HOME/export"
