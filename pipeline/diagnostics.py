"""Как меняются ответы при сдвиге, если модель и набор объектов фиксированы."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from . import config as c
from .data import split_data, translate


def paired_check(model_path):
    raw, sets = split_data()
    ref, val = sets["reference"], sets["valid"]
    y = raw.target[val] % 2

    def pixels(ids, shift):
        x = translate(raw.images[ids], shift).reshape(-1, 64).astype(int)
        return pd.DataFrame(x, columns=c.FEATURES)

    forest = RandomForestClassifier(n_estimators=100, random_state=c.SEED, n_jobs=1)
    forest.fit(pixels(ref, 0), raw.target[ref] % 2)
    models = {"A": forest, "B": joblib.load(model_path)}
    result = {"partition": "valid", "n": len(val), "seed": c.SEED}
    for arm, model in models.items():
        scores = {}
        flags = []
        for dx, name in [(0, "original"), (1, "shifted")]:
            pred = (model.predict_proba(pixels(val, dx))[:, 1] >= .5).astype(int)
            flags.append(pred == y)
            scores[name] = dict(correct=int(flags[-1].sum()), accuracy=float(flags[-1].mean()),
                                confusion=confusion_matrix(y, pred, labels=[0, 1]).tolist())
        before, after = flags
        scores["right_to_wrong"] = int(np.sum(before & ~after))
        scores["wrong_to_right"] = int(np.sum(~before & after))
        result[arm] = scores
    return result


if __name__ == "__main__":
    path = c.BASE / "paired_check.json"
    values = paired_check(c.ROOT / "models/best_model.pkl")
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n")
    print(path.read_text())
