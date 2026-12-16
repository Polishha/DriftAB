"""Повторить предсказания сохранённой модели B для строк из журнала."""
import csv
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
with (root / "results/predictions.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["arm"] == "B"]
# Используется локальный файл модели из доверенной копии репозитория.
model = joblib.load(root / "models/best_model.pkl")
features = pd.DataFrame([json.loads(r["features"]) for r in rows],
                        columns=[f"px{i:02d}" for i in range(64)])
scores = model.predict_proba(features)[:, 1]
np.testing.assert_allclose(scores, [float(r["probability"]) for r in rows], atol=1e-12)
assert list((scores >= .5).astype(int)) == [int(r["prediction"]) for r in rows]
print(f"Все {len(rows)} прогнозов B и их вероятности совпадают с журналом.")
