from __future__ import annotations

from pathlib import Path
from typing import Iterable


def ensure_dirs(paths: Iterable[Path]) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def mape(y_true, y_pred):
    import numpy as np

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.where(np.abs(y_true) < 1e-8, np.nan, y_true)
    return np.nanmean(np.abs((y_true - y_pred) / denom)) * 100.0


def smape(y_true, y_pred):
    import numpy as np

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom < 1e-8, np.nan, denom)
    return np.nanmean(np.abs(y_true - y_pred) / denom) * 100.0


def mae(y_true, y_pred):
    import numpy as np

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.nanmean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    import numpy as np

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.sqrt(np.nanmean((y_true - y_pred) ** 2)))
