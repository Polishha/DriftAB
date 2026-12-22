"""Стратификация по 10 цифрам до преобразования. Метку чётности считаем отдельно."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from . import config as c


def split_data():
    raw = load_digits()
    ids = np.arange(len(raw.target))
    def take(pool, n):
        return train_test_split(pool, train_size=n, random_state=c.SEED,
                                stratify=raw.target[pool])
    ref, pool = take(ids, 497)
    current, pool = take(pool, 550)
    valid, ab = take(pool, 150)
    assert len(set(np.concatenate([ref, current, valid, ab]))) == len(ids)
    return raw, dict(reference=ref, current=current, valid=valid, ab=ab)


def translate(images, shift):
    if shift not in (0, 1):
        raise ValueError("Смещение должно быть 0 или 1")
    out = images.copy()
    if shift:
        out[:, :, 1:] = images[:, :, :-1]
        out[:, :, 0] = 0  # Без циклического переноса правого столбца
    return out


def prepare(shift=1):
    raw, sets = split_data()
    manifest = {}
    for part, ids in sets.items():
        path = c.BASE / f"{part}.csv"
        if part == "reference" and path.exists():
            continue  # После выпуска новой версии база сравнения уже обновлена.
        dx = 0 if part == "reference" else shift
        x = translate(raw.images[ids], dx).reshape(-1, 64).astype(int)
        df = pd.DataFrame(x, columns=c.FEATURES)
        df.insert(0, "id", ids)
        df["y"] = raw.target[ids] % 2
        df.to_csv(path, index=False)
        manifest[part] = len(ids)
    return c.save("batch", dict(shift=shift, counts=manifest, seed=c.SEED))


def load(part):
    return pd.read_csv(c.BASE / f"{part}.csv").set_index("id")


def centroid(df):
    pixels = df[c.FEATURES].to_numpy(dtype=float)
    return pixels @ np.tile(np.arange(8), 8) / pixels.sum(axis=1).clip(min=1)


def psi(reference, current):
    # Децили строим только по эталону. Открытые края включают новые экстремумы.
    cuts = np.unique(np.quantile(reference, np.arange(1, 10) / 10))
    bins = np.r_[-np.inf, cuts, np.inf]
    def shares(values):
        n = np.histogram(values, bins=bins)[0].astype(float) + 0.5
        return n / n.sum()
    p, q = shares(reference), shares(current)
    return dict(psi=float(np.sum((q-p) * np.log(q/p))), edges=cuts.tolist(),
                reference_shares=p.tolist(), current_shares=q.tolist(),
                reference_mean=float(np.mean(reference)), current_mean=float(np.mean(current)))


def monitor():
    ref, cur = load("reference"), load("current")
    stats = psi(centroid(ref), centroid(cur))
    batch = hashlib.sha256((c.BASE / "current.csv").read_bytes()).hexdigest()
    new = batch != c.read("completed", {}).get("batch")
    active = c.read("routing", {}).get("active", False)
    drift = stats["psi"] > c.THRESHOLD
    stats.update(threshold=c.THRESHOLD, batch=batch, drift=drift, new_batch=new,
                 retrain=drift and new and not active, active=active,
                 reference_n=len(ref), current_n=len(cur))
    print("PSI = %.5f, порог = %.2f, переобучение = %s" %
          (stats["psi"], c.THRESHOLD, stats["retrain"]))
    return c.save("drift", stats)


def validate_partitions():
    """Проверка до обучения. Тестовые метки не участвуют в отборе модели."""
    seen = set()
    for name in ("reference", "current", "valid", "ab"):
        df = load(name)
        if df.empty or set(df.columns) != set(c.FEATURES + ["y"]):
            raise ValueError(f"{name}: ожидаются 64 признака и метка y")
        if df.index.has_duplicates or df.index.hasnans or seen.intersection(df.index):
            raise ValueError(f"{name}: пропуск, дубликат или пересечение идентификаторов")
        seen.update(df.index)
        x = df[c.FEATURES].to_numpy(dtype=float)
        if not np.isfinite(x).all() or x.max() > 16 or x.min() < 0:
            raise ValueError(f"{name}: яркости должны быть в диапазоне от 0 до 16")
        if not df.y.isin([0, 1]).all():
            raise ValueError(f"{name}: недопустимая метка")
        if name != "ab" and df.y.nunique() != 2:
            raise ValueError(f"{name}: для обучения и валидации нужны оба класса")
    return len(seen)
