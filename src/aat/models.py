from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import warnings

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import os

from .config import CFG
from .features import fourier_series


@dataclass
class FittedModel:
    model_type: str
    params: Dict[str, Any]
    fitted: Any


def fit_ets(s: pd.Series, seasonal: str) -> FittedModel:
    trend = "add" if seasonal == "additive" else "add"
    seasonal_periods = CFG.SEASONAL_PERIOD
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = ExponentialSmoothing(
            s.astype(float),
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        )
        res = mod.fit(optimized=True, use_brute=True)
    return FittedModel("ETS", {"trend": trend, "seasonal": seasonal}, res)


def fit_sarima(s: pd.Series, d: int, D: int) -> FittedModel:
    # Constrained grid for performance; further reduced in FAST mode
    fast = os.getenv("AAT_FAST", "0") == "1"
    if fast:
        p_values = [0, 1]
        q_values = [0, 1]
        P_values = [0]
        Q_values = [0, 1]
    else:
        p_values = [0, 1, 2]
        q_values = [0, 1, 2]
        P_values = [0, 1]
        Q_values = [0, 1]
    ssp = CFG.SEASONAL_PERIOD
    best_aic = np.inf
    best = None
    for p in p_values:
        for q in q_values:
            for P in P_values:
                for Q in Q_values:
                    order = (p, d, q)
                    sorder = (P, D, Q, ssp)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            mod = SARIMAX(
                                s.astype(float),
                                order=order,
                                seasonal_order=sorder,
                                enforce_stationarity=False,
                                enforce_invertibility=False,
                            )
                            res = mod.fit(disp=False)
                        if res.aic < best_aic:
                            best_aic = res.aic
                            best = (order, sorder, res)
                    except Exception:
                        continue
    if best is None:
        # Fallback
        mod = SARIMAX(s.astype(float), order=(1, d, 1), seasonal_order=(0, D, 0, ssp))
        res = mod.fit(disp=False)
        return FittedModel("SARIMA", {"order": (1, d, 1), "seasonal_order": (0, D, 0, ssp)}, res)
    order, sorder, res = best
    return FittedModel("SARIMA", {"order": order, "seasonal_order": sorder}, res)


def fit_fourier_arima(s: pd.Series, d: int, D: int, max_K: int = 5) -> FittedModel:
    import os
    if os.getenv("AAT_FAST", "0") == "1":
        max_K = min(max_K, 3)
    best = None
    best_aic = np.inf
    for K in range(1, max_K + 1):
        X = fourier_series(s.index, K=K)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = SARIMAX(
                    s.astype(float),
                    order=(1, d, 1),
                    seasonal_order=(0, D, 0, CFG.SEASONAL_PERIOD),
                    exog=X,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                res = mod.fit(disp=False)
            if res.aic < best_aic:
                best_aic = res.aic
                best = (K, res)
        except Exception:
            continue
    if best is None:
        # Fallback to sarima(1,d,1)
        return fit_sarima(s, d=d, D=D)
    K, res = best
    return FittedModel("FourierARIMA", {"order": (1, d, 1), "K": K}, res)


def maybe_fit_prophet(s: pd.Series) -> Optional[FittedModel]:
    try:
        from prophet import Prophet  # type: ignore
    except Exception:
        return None
    # Prophet expects a dataframe with ds, y
    df = pd.DataFrame({"ds": s.index, "y": s.values})
    m = Prophet(seasonality_mode="multiplicative" if s.std() / max(s.mean(), 1e-6) > 0.1 else "additive")
    m.add_seasonality(name="yearly", period=365.25, fourier_order=5)
    m.fit(df)
    return FittedModel("Prophet", {}, m)
