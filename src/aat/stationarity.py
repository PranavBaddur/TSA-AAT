from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from .config import CFG


def suggest_diffs(s: pd.Series) -> Tuple[int, int]:
    # Suggest (d, D) by simple tests
    d = 0
    D = 0

    def adf_stat(x):
        try:
            return adfuller(x.dropna(), autolag="AIC")[1]
        except Exception:
            return 1.0

    p = adf_stat(s)
    if p > 0.05:
        d = 1
        p2 = adf_stat(s.diff())
        if p2 > 0.05:
            d = 2

    # Seasonal differencing check using period correlations
    if CFG.SEASONAL_PERIOD and len(s) > CFG.SEASONAL_PERIOD * 2:
        scorr = s.autocorr(CFG.SEASONAL_PERIOD)
        if scorr and scorr > 0.5:
            D = 1
    return d, D
