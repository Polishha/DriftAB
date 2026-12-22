"""Сверка повторного запуска Airflow с результатами из репозитория."""
import csv
import json
from pathlib import Path
import sys


def compare(original, replay):
    def read_rows(folder, name):
        with (folder / (name + ".csv")).open(encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def index(folder):
        rows = read_rows(folder, "predictions")
        fields = ("arm", "version", "b_percent", "features", "prediction", "probability", "truth")
        values = {row["user_id"]: tuple(row[k] for k in fields) for row in rows}
        if len(values) != len(rows):
            raise ValueError("Повтор одного идентификатора")
        return values

    before, after = [json.loads((d / "report.json").read_text(encoding="utf-8"))
                     for d in (original, replay)]
    ref, cur = index(original), index(replay)
    if ref != cur or not ref:
        raise ValueError("Прогнозы, группы или входные данные различаются")
    excluded = {"experiment", "start", "end"}
    if ({k: v for k, v in before.items() if k not in excluded} !=
            {k: v for k, v in after.items() if k not in excluded}):
        raise ValueError("Итоговые отчёты различаются")
    if read_rows(original, "airflow_tasks") != read_rows(replay, "airflow_tasks"):
        raise ValueError("Состояния задач Airflow различаются")
    responses = read_rows(replay, "http")
    if len(responses) != 2 * len(ref) or any(row["status"] != "200" for row in responses):
        raise ValueError("Не все запросы выполнены успешно")
    first, second = [read_rows(d, "leaderboard") for d in (original, replay)]
    ranking = [r["algorithm"] for r in first]
    if ranking != [r["algorithm"] for r in second]:
        raise ValueError("Порядок моделей изменился")
    differences = []
    for row, other in zip(first, second):
        for key in row:
            if key != "TT (Sec)" and row[key] != other[key]:
                differences.append(dict(algorithm=row["algorithm"], metric=key,
                                        original=row[key], replay=other[key]))
    return dict(original_experiment=before["experiment"], replay_experiment=after["experiment"],
                start=after["start"], end=after["end"], matched_predictions=len(cur),
                http_200=len(responses), airflow_tasks_match=True, ab_metrics_match=True,
                accuracy={key: after[key]["accuracy"] for key in ("A", "B")},
                registry_after=after["registry_after"], cv_ranking=ranking,
                cv_differences_excluding_time=differences)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python3 tools/compare_runs.py <каталог экспорта Airflow>")
    root = Path(__file__).resolve().parents[1]
    result = compare(root / "results", Path(sys.argv[1]))
    print(json.dumps(result, indent=2, ensure_ascii=False))
