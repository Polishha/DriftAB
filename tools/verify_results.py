"""Независимый пересчёт результатов из CSV. Достаточно стандартного Python 3."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def verify(folder):
    def get(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))

    def rows(name):
        with (folder / (name + ".csv")).open(encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def close(x, y):
        assert math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-12), (x, y)

    report, state = get("report"), get("experiment")
    for item in ("control", "drift"):
        if not (folder / (item + ".json")).exists():
            continue
        d = get(item)
        value = sum((p-q) * math.log(p/q)
                    for p, q in zip(d["reference_shares"], d["current_shares"]))
        close(value, d["psi"])
        assert (value > d["threshold"]) == d["drift"]
    events = rows("predictions")
    assert len({r["user_id"] for r in events}) == len(events) == 600
    for row in events:
        assert row["experiment"] == report["experiment"] == state["experiment"]
        number = int(hashlib.sha256(row["user_id"].encode()).hexdigest()[:16], 16) % 100
        assert row["arm"] == ("B" if number < int(row["b_percent"]) else "A")
        assert row["version"] == state[row["arm"]]
        assert len(json.loads(row["features"])) == 64
        assert row["feedback_at"] >= row["ts"]
        assert int(row["prediction"]) == int(float(row["probability"]) >= .5)
    counts, acc = [], []
    for arm in "AB":
        actual = report[arm]
        group = [r for r in events if r["arm"] == arm]
        matrix = [[0, 0], [0, 0]]
        probabilities = [[], []]
        for r in group:
            y = int(r["truth"])
            matrix[y][int(r["prediction"])] += 1
            probabilities[y].append(float(r["probability"]))
        assert matrix == actual["confusion"]
        (tn, fp), (fn, tp) = matrix
        assert len(group) == actual["n"]
        assert tn+tp == actual["correct"] and fn+fp == actual["errors"]
        counts.append([tn+tp, fn+fp])
        acc.append((tn+tp)/len(group))
        close(acc[-1], actual["accuracy"])
        close(tp/(tp+fp), actual["precision"])
        close(tp/(tp+fn), actual["recall"])
        close(2*tp/(2*tp+fp+fn), actual["f1"])
        neg, pos = probabilities
        auc = sum((x > y) + 0.5*(x == y) for x in pos for y in neg) / (len(pos)*len(neg))
        close(auc, actual["roc_auc"])
        print(arm, "n =", len(group), "accuracy = %.4f" % acc[-1], "матрица", matrix)
    close(acc[1] - acc[0], report["accuracy_diff"])
    (a, b), (u, v) = counts
    chi = (a*v - b*u)**2 * (a+b+u+v) / ((a+b)*(u+v)*(a+u)*(b+v))
    if report["test"] == "Pearson chi-square":
        close(chi, report["chi2"])
        p = math.erfc(math.sqrt(chi/2))
        assert math.isclose(p, report["p_value"], rel_tol=1e-8)
    runs = {run["id"]: run for run in get("mlflow_runs")}
    for row in rows("leaderboard"):
        assert any(run["name"] == row["Model"] and run["params"] and
                   run["status"] == "FINISHED" and
                   abs(run["metrics"]["Accuracy"] - float(row["Accuracy"])) < 1e-6
                   for run in runs.values())
    assert runs[state["candidate_run"]]["id"] == get("candidate")["run"]
    assert all(report["checks"].values()) == report["promote"]
    new = "B" if report["promote"] else "A"
    assert report["registry_after"][state[new]] == "Production"
    print("Проверка пройдена. Production v" + state[new])


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "results"
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
