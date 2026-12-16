"""Команды для запуска отдельных шагов и сквозной демонстрации."""
import argparse
import json
from . import config as c


def initialize(shift):
    from .data import prepare
    from .models import bootstrap
    if c.read("routing", {}).get("active"):
        raise RuntimeError("Завершите активный тест перед сменой данных")
    prepare(shift)
    print("Текущая версия:", bootstrap()["A"])


def check():
    from .data import monitor
    result = monitor()
    if not result["drift"] and not c.read("completed"):
        c.save("control", result)
    return result["retrain"]


def run(cmd, shift=1):
    if cmd == "init":
        initialize(shift)
    elif cmd == "monitor":
        return check()
    elif cmd == "train":
        from .models import train
        train()
    elif cmd == "stage":
        from .models import stage
        return stage()
    elif cmd == "replay":
        from .replay import replay
        replay()
    elif cmd == "analyze":
        from .analysis import analyze, export
        analyze()
        export()
    elif cmd == "demo":
        if c.read("routing") or (c.BASE / "mlflow.db").exists():
            raise SystemExit("Для нового demo задайте новый DRIFT_HOME, например DRIFT_HOME=.runtime/run2")
        initialize(0)
        if check():
            raise RuntimeError("Дрейф уже есть в контроле. Проверьте порог.")
        initialize(1)
        if check():
            run("train")
            if run("stage"):
                run("replay")
                run("analyze")
    elif cmd == "status":
        print(json.dumps({key: c.read(key) for key in ["routing", "drift", "report"]},
                         ensure_ascii=False, indent=2))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["init", "monitor", "train", "stage", "replay",
                                        "analyze", "status", "demo"])
    parser.add_argument("--shift", type=int, default=1, choices=[0, 1])
    args = parser.parse_args()
    go = run(args.cmd, args.shift)
    if args.cmd in ("monitor", "stage"):
        print("CONTINUE=1" if go else "CONTINUE=0")
