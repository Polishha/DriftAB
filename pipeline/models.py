"""Обучение, контроль качества и регистрация неизменяемых версий."""
import hashlib
import shutil

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from . import config as c
from .data import load

EXPERIMENT = "digits-automl"
CANDIDATES = ("lr", "rf", "et", "knn", "lightgbm")


def client():
    mlflow.set_tracking_uri(c.TRACKING)
    return MlflowClient()


def setup_tracking():
    api = client()
    if api.get_experiment_by_name(EXPERIMENT) is None:
        location = (c.BASE / "artifacts").as_uri() if c.TRACKING.startswith("sqlite:") else None
        api.create_experiment(EXPERIMENT, artifact_location=location)
    mlflow.set_experiment(EXPERIMENT)
    return api


def code_id():
    files = sorted((c.ROOT / "pipeline").glob("*.py")) + [c.ROOT / "app.py", c.ROOT / "dags/drift_ab.py"]
    return hashlib.sha256(b"".join(p.read_bytes() for p in files if p.exists())).hexdigest()


def log_model(model, title, sample, params, metrics, files=()):
    setup_tracking()
    with mlflow.start_run(run_name=title) as run:
        mlflow.set_tag("code_sha256", code_id())
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for file in files:
            mlflow.log_artifact(str(c.BASE / file))
        # Явные зависимости исключают повторный подбор окружения для каждого запуска.
        mlflow.sklearn.log_model(model, "model", input_example=sample.iloc[:2],
                                 pip_requirements=str(c.ROOT / "requirements.txt"))
        return run.info.run_id


def register(run_id, stage):
    api = client()
    version = mlflow.register_model(f"runs:/{run_id}/model", c.NAME)
    api.transition_model_version_stage(c.NAME, version.version, stage,
                                       archive_existing_versions=True)
    return str(version.version)


def bootstrap():
    if c.read("routing"):
        return c.read("routing")
    ref = load("reference")
    x = ref[c.FEATURES]
    baseline = RandomForestClassifier(n_estimators=100, random_state=c.SEED, n_jobs=1)
    baseline.fit(x, ref.y)
    run_id = log_model(baseline, "baseline-A", x, baseline.get_params(), {"n_train": len(x)})
    a = register(run_id, "Production")
    c.token()
    return c.save("routing", dict(active=False, A=a, B=None, experiment="baseline",
                                  b_percent=0, baseline_run=run_id))


def train():
    from pycaret.classification import ClassificationExperiment
    drift = c.read("drift")
    if not drift or not drift["retrain"]:
        raise RuntimeError("Обучение разрешено только после обнаружения дрейфа")
    if hashlib.sha256((c.BASE / "current.csv").read_bytes()).hexdigest() != drift["batch"]:
        raise RuntimeError("После проверки изменилась партия. Повторите мониторинг.")
    train, valid = load("current"), load("valid")
    if not train.index.intersection(valid.index).empty:
        raise ValueError("Утечка между обучением и валидацией")
    setup_tracking()
    exp = ClassificationExperiment()
    exp.setup(data=train.reset_index(drop=True), test_data=valid.reset_index(drop=True),
              target="y", index=False, session_id=c.SEED, fold=5,
              fold_strategy="stratifiedkfold", fold_shuffle=True, n_jobs=1,
              html=False, verbose=False, log_experiment=True, experiment_name=EXPERIMENT,
              log_plots=False, log_data=False, system_log=False)
    try:
        # PyCaret переобучает победителя на всей обучающей части. Валидацию не добавляем.
        best_model = exp.compare_models(include=list(CANDIDATES), sort="Accuracy",
                                        fold=5, round=6, errors="raise", verbose=False)
        table = exp.pull().copy()
        if len(table) != len(CANDIDATES):
            raise RuntimeError("Неполное сравнение алгоритмов")
        print(table.to_string())
        table.to_csv(c.BASE / "leaderboard.csv", index_label="algorithm")
        pipeline, _ = exp.save_model(best_model, str(c.BASE / "best_model"), verbose=False)
    finally:
        while mlflow.active_run():
            mlflow.end_run()
    x = valid[c.FEATURES]
    pred = pipeline.predict(x)
    metrics = dict(cv_accuracy=float(table.iloc[0]["Accuracy"]), psi=drift["psi"],
                   valid_accuracy=float(accuracy_score(valid.y, pred)),
                   valid_recall=float(recall_score(valid.y, pred)),
                   valid_auc=float(roc_auc_score(valid.y, pipeline.predict_proba(x)[:, 1])))
    best = str(table.iloc[0]["Model"])
    run = log_model(pipeline, "candidate-B", x,
                    dict(algorithm_name=best, n_train=len(train), folds=5, batch=drift["batch"],
                         **best_model.get_params()), metrics, ("leaderboard.csv", "drift.json"))
    info = dict(run=run, winner=best, metrics=metrics, batch=drift["batch"])
    print(info)
    return c.save("candidate", info)


def stage():
    candidate = c.read("candidate")
    state = c.read("routing")
    if state.get("candidate_run") == candidate["run"]:
        return state["active"]
    if state["active"] or candidate["batch"] != c.read("drift")["batch"]:
        raise RuntimeError("Эксперимент уже запущен или партия изменилась")
    m = candidate["metrics"]
    passed = m["valid_accuracy"] >= c.STAGING_ACC and m["valid_recall"] >= c.STAGING_REC
    if not passed:
        c.save("completed", dict(batch=candidate["batch"], decision="validation_failed"))
        print("Порог валидации не пройден. A остаётся в Production.")
        return False
    b = register(candidate["run"], "Staging")
    state.update(active=True, B=b, candidate_run=candidate["run"],
                 experiment="ab-" + candidate["run"][:12], b_percent=c.B_PERCENT)
    c.save("routing", state)
    c.save("experiment", state)
    print(f"A v{state['A']} Production, B v{b} Staging, трафик B {c.B_PERCENT}%")
    return True


def finish(promote):
    state = c.read("routing")
    candidate = c.read("candidate")
    if not state["active"] or candidate["run"] != state["candidate_run"]:
        raise RuntimeError("Нет активного теста для выбранной модели")
    api = client()
    version = state["B"]
    target = "Production" if promote else "Archived"
    api.transition_model_version_stage(c.NAME, version, target, archive_existing_versions=promote)
    if promote:
        shutil.copyfile(c.BASE / "current.csv", c.BASE / "reference.csv")
        state.update(A=version, baseline_run=state["candidate_run"])
    c.save("completed", dict(batch=candidate["batch"], decision=target, B=version))
    state.update(active=False, B=None, b_percent=0, experiment="after-" + state["experiment"])
    c.save("routing", state)
    return {str(v.version): v.current_stage
            for v in api.search_model_versions(f"name='{c.NAME}'")}


def load_version(version):
    client()
    return mlflow.sklearn.load_model(f"models:/{c.NAME}/{version}")
