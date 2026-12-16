import json
import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
BASE = Path(os.getenv("DRIFT_HOME", ROOT / ".runtime")).resolve()
BASE.mkdir(exist_ok=True, parents=True)
SEED = 42
NAME = "digits-parity"
TRACKING = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{BASE / 'mlflow.db'}")
FEATURES = [f"px{i:02d}" for i in range(64)]
THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", ".2"))
STAGING_ACC = float(os.getenv("STAGING_ACCURACY", ".85"))
STAGING_REC = float(os.getenv("STAGING_RECALL", ".85"))
B_PERCENT = int(os.getenv("B_PERCENT", "50"))
MIN_N = int(os.getenv("MIN_PER_ARM", "250"))
MIN_GAIN = float(os.getenv("MIN_GAIN", ".02"))
MAX_DROP = float(os.getenv("MAX_RECALL_DROP", ".02"))
ALPHA = float(os.getenv("ALPHA", ".05"))
if not (0 <= B_PERCENT <= 100 and THRESHOLD >= 0 and MIN_N > 0 and 0 < ALPHA < 1
        and all(0 <= v <= 1 for v in (STAGING_ACC, STAGING_REC, MIN_GAIN, MAX_DROP))):
    raise ValueError("Проверьте значения порогов и долю B в .env")


def read(name, default=None):
    f = BASE / (name + ".json")
    return json.loads(f.read_text()) if f.is_file() else default


def save(name, value):
    path = BASE / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    return value


def token():
    if os.getenv("ADMIN_TOKEN"):
        return os.environ["ADMIN_TOKEN"]
    f = BASE / "admin.key"
    if not f.exists():
        with os.fdopen(os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
            out.write(secrets.token_hex(24))
    return f.read_text().strip()
