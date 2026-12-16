"""Flask API для локального A/B-теста. Не выставлять стенд в публичную сеть."""
import hashlib
import hmac
import json
import math
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache

from pipeline import config as c
from flask import Flask, request, g
import pandas as pd
from pipeline.models import load_version


@contextmanager
def db():
    conn = sqlite3.connect(c.BASE / "events.db", timeout=15)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def bucket(user_id):
    return int(hashlib.sha256(str(user_id).encode()).hexdigest()[:16], 16) % 100


def group(user_id, percent):
    return "B" if bucket(user_id) < percent else "A"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16384
    secret = c.token()
    model = lru_cache(maxsize=3)(load_version)
    with db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS predictions(
            experiment TEXT, user_id TEXT, ts TEXT, arm TEXT, version TEXT,
            b_percent INTEGER, features TEXT, prediction INTEGER, probability REAL,
            truth INTEGER, feedback_at TEXT, PRIMARY KEY(experiment, user_id));
        CREATE TABLE IF NOT EXISTS access_log(
            ts TEXT, method TEXT, path TEXT, status INTEGER, duration_ms REAL);
        """)

    @app.before_request
    def before():
        g.start = time.perf_counter()

    @app.after_request
    def audit(response):
        with db() as conn:
            conn.execute("INSERT INTO access_log VALUES(?,?,?,?,?)",
                         (utcnow(), request.method, request.path, response.status_code,
                          round((time.perf_counter() - g.start) * 1000, 3)))
        return response

    def authorized():
        return hmac.compare_digest(request.headers.get("X-Admin-Token", ""), secret)

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    @app.get("/health")
    def health():
        state = c.read("routing")
        if not state:
            return dict(error="Сначала запустите init"), 503
        return {k: state[k] for k in ("active", "A", "B", "b_percent", "experiment")}

    @app.post("/traffic")
    def traffic():
        if not authorized():
            return dict(error="Требуется ключ администратора"), 403
        p = body().get("b_percent")
        if type(p) is not int or not 0 <= p <= 100:
            return dict(error="b_percent должен быть целым от 0 до 100"), 400
        state = c.read("routing", {})
        if not state.get("active"):
            return dict(error="Нет модели в Staging"), 409
        state["b_percent"] = p
        c.save("routing", state)
        return dict(b_percent=p, a_percent=100-p)

    @app.post("/predict")
    def predict():
        data = body()
        f = data.get("features")
        uid = data.get("user_id")
        if type(uid) not in (str, int) or not str(uid).strip() or len(str(uid)) > 100:
            return dict(error="Укажите user_id"), 400
        if not isinstance(f, list) or len(f) != 64 or not all(
                type(x) in (float, int) and 0 <= x <= 16 and math.isfinite(x) for x in f):
            return dict(error="Ожидаются 64 яркости от 0 до 16"), 400
        state = c.read("routing")
        if not state:
            return dict(error="Сначала запустите init"), 503
        uid, exp = str(uid), state["experiment"]
        p = state["b_percent"] if state["active"] else 0
        arm = group(uid, p)
        version = state[arm]
        encoded = json.dumps(f, separators=(",", ":"))
        # Один объект на участника. Повторный запрос возвращает сохранённый результат.
        with db() as conn:
            existing = conn.execute("""SELECT features,arm,version,prediction,probability
                FROM predictions WHERE experiment=? AND user_id=?""", (exp, uid)).fetchone()
            if existing is not None:
                original, arm, version, pred, prob = existing
                if original != encoded:
                    return dict(error="Этот user_id уже связан с другим объектом"), 409
            else:
                x = pd.DataFrame([f], columns=c.FEATURES)
                prob = float(model(version).predict_proba(x)[0, 1])
                pred = int(prob >= .5)
                conn.execute("""INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,NULL,NULL)""",
                             (exp, uid, utcnow(), arm, version, p, encoded, pred, prob))
        return dict(experiment=exp, user_id=uid, arm=arm, version=version,
                    prediction=pred, probability=prob)

    @app.post("/feedback")
    def feedback():
        if not authorized():
            return dict(error="Требуется ключ администратора"), 403
        data = body()
        y, exp = data.get("truth"), data.get("experiment")
        if type(y) is not int or y not in (0, 1) or not isinstance(exp, str):
            return dict(error="Укажите experiment, user_id и truth (0 или 1)"), 400
        with db() as conn:
            cur = conn.execute("""UPDATE predictions SET truth=?, feedback_at=?
                WHERE experiment=? AND user_id=? AND truth IS NULL""",
                               (y, utcnow(), exp, str(data.get("user_id"))))
            if cur.rowcount != 1:
                return dict(error="Прогноз не найден или уже размечен"), 409
        return dict(saved=True)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.getenv("PORT", "5050")), threaded=False)
