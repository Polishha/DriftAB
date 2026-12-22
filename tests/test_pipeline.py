import numpy as np
import pandas as pd
import pytest
from pipeline import config as c
from pipeline import data, models
from pipeline.analysis import compare
import app


@pytest.fixture(autouse=True)
def temp(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "BASE", tmp_path)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    monkeypatch.setattr(c, "THRESHOLD", .20)
    monkeypatch.setattr(c, "MIN_N", 250)


def test_disjoint_sets():
    raw, sets = data.split_data()
    assert [len(v) for v in sets.values()] == [497, 550, 150, 600]
    assert len(set(np.concatenate(list(sets.values())))) == len(raw.target)


def test_shift_without_wraparound():
    x = np.arange(64).reshape(1, 8, 8)
    moved = data.translate(x, 1)
    assert (moved[:, :, 0] == 0).all()
    assert (moved[:, :, 1:] == x[:, :, :-1]).all()


def test_psi_identical():
    assert data.psi(np.arange(100), np.arange(100))["psi"] == 0


def test_drift_and_strict_threshold(monkeypatch):
    data.prepare(0)
    assert not data.monitor()["retrain"]
    data.prepare(1)
    stats = data.monitor()
    assert stats["retrain"]
    monkeypatch.setattr(c, "THRESHOLD", stats["psi"])
    assert not data.monitor()["retrain"]


def test_no_repeat_batch():
    data.prepare(1)
    stats = data.monitor()
    c.save("completed", {"batch": stats["batch"]})
    assert not data.monitor()["retrain"]


def test_bad_candidate_never_registered(monkeypatch):
    c.save("candidate", dict(run="test", batch="q", metrics=dict(valid_accuracy=.4, valid_recall=.3)))
    c.save("routing", dict(active=False, A="1"))
    c.save("drift", dict(batch="q"))
    monkeypatch.setattr(models, "register", lambda *args: pytest.fail("Недопустимый переход"))
    assert not models.stage()
    assert c.read("routing")["A"] == "1"


def test_split():
    assert app.group("same", 0) == "A" and app.group("same", 100) == "B"
    assert 2800 < sum(app.group(i, 30) == "B" for i in range(10000)) < 3200


@pytest.fixture
def api(monkeypatch):
    class Fixed:
        def predict_proba(self, x):
            return np.array([[.2, .8]])
    monkeypatch.setattr(app, "load_version", lambda version: Fixed())
    c.save("routing", dict(experiment="test", active=True, A="5", B="6", b_percent=0))
    return app.create_app().test_client()


def test_traffic_and_idempotency(api):
    payload = dict(user_id="n1", features=[0]*64)
    assert api.post("/predict", json=payload).json["version"] == "5"
    headers = {"X-Admin-Token": c.token()}
    assert api.post("/traffic", json={"b_percent": 100}, headers=headers).status_code == 200
    assert api.post("/predict", json=payload).json["arm"] == "A"
    payload["user_id"] = "n2"
    assert api.post("/predict", json=payload).json["version"] == "6"
    payload["features"] = [1]*64
    assert api.post("/predict", json=payload).status_code == 409
    with app.db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 2


def test_feedback(api):
    api.post("/predict", json=dict(user_id=8, features=[0]*64))
    body = dict(user_id=8, experiment="test", truth=1)
    assert api.post("/feedback", json=body).status_code == 403
    headers = {"X-Admin-Token": c.token()}
    assert api.post("/feedback", json=body, headers=headers).status_code == 200
    assert api.post("/feedback", json=body, headers=headers).status_code == 409


def test_bad_input_and_access_log(api):
    assert api.post("/traffic", json={"b_percent": 40}).status_code == 403
    assert api.post("/traffic", headers={"X-Admin-Token": c.token()},
                    json={"b_percent": 101}).status_code == 400
    for features in ([1], [17]*64, ["x"]*64, [None]*64):
        assert api.post("/predict", json=dict(user_id=1, features=features)).status_code == 400
    with app.db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM access_log").fetchone()[0] == 6


def sample(n, improve):
    rows = []
    for arm in "AB":
        for i in range(n):
            truth = i % 2
            pred = (truth if i else 1) if arm == "B" and improve else int(i % 4 >= 2)
            rows.append(dict(user_id=arm+str(i), arm=arm, truth=truth, prediction=pred,
                             probability=float(pred)))
    return pd.DataFrame(rows)


def test_clear_improvement():
    result = compare(sample(300, True))
    assert result["promote"] and result["ci95"][0] > 0


def test_insufficient_data():
    assert not compare(sample(30, True))["promote"]


def test_no_advantage():
    assert not compare(sample(300, False))["promote"]


def test_incomplete_labels():
    rows = sample(300, True)
    rows.loc[0, "truth"] = np.nan
    with pytest.raises(ValueError):
        compare(rows)


def test_missing_arm():
    rows = sample(300, True)
    with pytest.raises(ValueError):
        compare(rows[rows.arm == "A"])


def test_recall_guard():
    rows = sample(300, False)
    rows.loc[rows.arm == "B", ["prediction", "probability"]] = 0
    rows.loc[rows.arm == "A", ["prediction", "probability"]] = 1 - rows.loc[rows.arm == "A", "truth"].to_numpy()[:,None].repeat(2, axis=1)
    rows.loc[(rows.arm == "A") & (rows.truth == 1) & (rows.index % 6 == 1), "prediction"] = 1
    result = compare(rows)
    assert result["checks"]["gain"] and not result["checks"]["recall"]
    assert not result["promote"]


def test_complete_input_contract():
    data.prepare(1)
    assert data.validate_partitions() == 1797


@pytest.mark.parametrize("problem", ["id_overlap", "duplicate", "range", "label", "missing"])
def test_invalid_batch(problem):
    data.prepare(1)
    path = c.BASE / "ab.csv"
    frame = pd.read_csv(path)
    if problem == "id_overlap":
        frame.loc[0, "id"] = data.load("current").index[0]
    elif problem == "duplicate":
        frame.loc[0, "id"] = frame.loc[1, "id"]
    elif problem == "range":
        frame.loc[0, "px00"] = 17
    elif problem == "label":
        frame.loc[0, "y"] = -1
    else:
        frame = frame.drop(columns=["px17"])
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        data.validate_partitions()
