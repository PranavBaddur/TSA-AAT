from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG


def fourier_series(index: pd.DatetimeIndex, K: int, m: int | None = None) -> pd.DataFrame:
    m = m or CFG.SEASONAL_PERIOD
    t = np.arange(1, len(index) + 1)
    cols = {}
    for k in range(1, K + 1):
        cols[f"sin_{k}"] = np.sin(2 * np.pi * k * t / m)
        cols[f"cos_{k}"] = np.cos(2 * np.pi * k * t / m)
    return pd.DataFrame(cols, index=index)
