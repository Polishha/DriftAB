"""Единица анализа — одно уникальное изображение. Первичная метрика — accuracy."""
import json
import shutil

import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, ttest_ind
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)
from statsmodels.stats.proportion import confint_proportions_2indep
from app import db
from . import config as c
from .models import client, finish, EXPERIMENT


def metrics(rows):
    y, pred = rows.truth, rows.prediction
    matrix = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    correct = int((y == pred).sum())
    return dict(n=len(rows), correct=correct, errors=len(rows)-correct,
                accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                roc_auc=float(roc_auc_score(y, rows.probability)) if y.nunique() == 2 else None,
                confusion=matrix, errors_per_1000=1000 * (1 - correct/len(rows)))


def compare(events):
    if events.user_id.duplicated().any() or events.truth.isna().any():
        raise ValueError("Нужны уникальные наблюдения с подтверждёнными метками")
    data = {g: events[events.arm == g] for g in "AB"}
    if min(map(len, data.values())) == 0:
        raise ValueError("Нужны обе группы. Пересмотрите долю B до начала теста.")
    a, b = [metrics(data[g]) for g in "AB"]
    table = [[r["correct"], r["errors"]] for r in (a, b)]
    if not a["errors"] + b["errors"] or not a["correct"] + b["correct"]:
        name, chi, p = "degenerate", None, 1.0
    else:
        chi, p, _, expected = chi2_contingency(table, correction=False)
        chi, p, name = float(chi), float(p), "Pearson chi-square"
        if expected.min() < 5:
            name, chi, p = "Fisher exact", None, float(fisher_exact(table).pvalue)
    x, y = [(v.truth == v.prediction).astype(float) for v in data.values()]
    # Дополнительное сравнение средних индикатора правильного ответа.
    welch = None
    if min(len(x), len(y)) > 1 and x.var() + y.var() > 0:
        welch = float(ttest_ind(y, x, equal_var=False).pvalue)
    bounds = confint_proportions_2indep(b["correct"], b["n"], a["correct"], a["n"],
                                        compare="diff", method="newcomb", alpha=.05)
    gain, recall_change = b["accuracy"] - a["accuracy"], b["recall"] - a["recall"]
    gates = dict(enough_data=min(a["n"], b["n"]) >= c.MIN_N,
                 both_classes=all(r["roc_auc"] is not None for r in (a, b)),
                 significant=p < c.ALPHA, gain=gain >= c.MIN_GAIN,
                 recall=recall_change >= -c.MAX_DROP)
    return dict(A=a, B=b, accuracy_diff=gain, recall_diff=recall_change,
                ci95=[float(x) for x in bounds], test=name, chi2=chi, p_value=p,
                welch_p=welch, errors_avoided_per_1000=gain*1000,
                thresholds=dict(alpha=c.ALPHA, min_gain=c.MIN_GAIN, min_per_arm=c.MIN_N,
                                max_recall_drop=c.MAX_DROP), checks=gates, promote=all(gates.values()))


def analyze():
    state = c.read("experiment")
    if not c.read("routing", {}).get("active"):
        raise ValueError("Нет незавершённого A/B-теста")
    with db() as conn:
        rows = pd.read_sql_query("SELECT * FROM predictions WHERE experiment=? ORDER BY ts",
                                 conn, params=(state["experiment"],))
        http = pd.read_sql_query("SELECT * FROM access_log ORDER BY ts", conn)
    expected_ids = set(pd.read_csv(c.BASE / "ab.csv", dtype={"id": str}).id)
    if set(rows.user_id) != expected_ids:
        raise ValueError("Состав A/B не совпадает с отложенной выборкой. Завершите replay.")
    if any((rows[rows.arm == g].version != state[g]).any() for g in "AB"):
        raise ValueError("Обнаружена подмена версии")
    result = compare(rows)
    result.update(experiment=state["experiment"], versions={g: state[g] for g in "AB"},
                  start=rows.ts.min(), end=rows.feedback_at.max())
    rows.to_csv(c.BASE / "predictions.csv", index=False)
    http.to_csv(c.BASE / "http.csv", index=False)
    api = client()
    for arm, key in (("A", "baseline_run"), ("B", "candidate_run")):
        for metric, value in result[arm].items():
            if isinstance(value, (int, float)):
                api.log_metric(state[key], "ab_" + metric, value)
    api.log_metric(state["candidate_run"], "ab_p_value", result["p_value"])
    api.log_metric(state["candidate_run"], "ab_accuracy_diff", result["accuracy_diff"])
    result["registry_after"] = finish(result["promote"])
    c.save("report", result)
    for name in ("report.json", "predictions.csv", "http.csv"):
        api.log_artifact(state["candidate_run"], str(c.BASE / name), "ab")
    runs = api.search_runs([api.get_experiment_by_name(EXPERIMENT).experiment_id])
    history = [dict(id=r.info.run_id, name=r.info.run_name, status=r.info.status,
                    params=r.data.params, metrics=r.data.metrics) for r in runs]
    c.save("mlflow_runs", history)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def export():
    if not c.read("report"):
        raise RuntimeError("Сначала завершите A/B-тест")
    folder = c.BASE / "export"
    folder.mkdir(exist_ok=True)
    names = ("candidate.json", "experiment.json", "report.json", "predictions.csv",
             "http.csv", "leaderboard.csv", "mlflow_runs.json", "drift.json", "control.json")
    for name in names:
        if (c.BASE / name).is_file():
            shutil.copyfile(c.BASE / name, folder / name)
    print("Результаты:", folder)
