"""600 запросов к настоящему HTTP-серверу на свободном локальном порту."""
import logging
from threading import Thread

import requests
from werkzeug.serving import make_server
from app import create_app, db
from . import config as c
from .data import load


def replay():
    state = c.read("routing", {})
    if not state.get("active"):
        raise RuntimeError("Эксперимент не активен")
    app = create_app()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    server = make_server("127.0.0.1", 0, app)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}"
    rows = load("ab")
    with db() as conn:
        done = {r[0] for r in conn.execute(
            "SELECT user_id FROM predictions WHERE experiment=? AND truth IS NOT NULL",
            (state["experiment"],))}
    try:
        with requests.Session() as session:
            session.trust_env = False
            for n, (uid, row) in enumerate(rows.iterrows(), start=1):
                uid = str(uid)
                if uid in done:
                    continue
                payload = dict(user_id=uid, features=row[c.FEATURES].tolist())
                r = session.post(url + "/predict", json=payload, timeout=60)
                r.raise_for_status()
                pred = r.json()
                if pred["experiment"] != state["experiment"]:
                    raise ValueError("Эксперимент изменился во время теста")
                y = dict(user_id=uid, experiment=pred["experiment"], truth=int(row.y))
                f = session.post(url + "/feedback", json=y, timeout=15,
                                 headers={"X-Admin-Token": c.token()})
                f.raise_for_status()
                if n % 100 == 0:
                    print(f"Получено меток: {n} / {len(rows)}", flush=True)
    finally:
        server.shutdown()
        worker.join(timeout=10)
        server.server_close()
