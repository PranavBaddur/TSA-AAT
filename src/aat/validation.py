from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import CFG
from .metrics import compute_metrics_df


@dataclass
class CVResult:
    metrics: pd.DataFrame
    forecasts: pd.DataFrame


def rolling_origin_cv(
    s: pd.Series,
    fitters: Dict[str, Callable[[pd.Series], Tuple[object, Dict]]],
    forecast_horizon: int = CFG.FORECAST_HORIZON,
    start_date: str = CFG.VALIDATION_START_DATE,
) -> Dict[str, CVResult]:
    s = s.sort_index()
    start_ts = pd.Timestamp(start_date)
    results: Dict[str, CVResult] = {}
    origins = [t for t in s.index if t >= start_ts]
    if len(origins) == 0:
        # Fallback: use last N timestamps as origins
        import os
        fast = os.getenv("AAT_FAST", "0") == "1"
        n = 6 if fast else CFG.FORECAST_HORIZON
        n = min(n, len(s))
        origins = list(s.index[-n:])

    for model_name, fitter in fitters.items():
        rows = []
        fcasts = []
        for origin in tqdm(origins, desc=f"CV {model_name}", leave=False):
            train = s[:origin].dropna()
            if len(train) < CFG.SEASONAL_PERIOD * 2:
                continue
            try:
                fitted, meta = fitter(train)
            except Exception:
                continue
            # Forecast next H steps or until series end
            inferred = pd.infer_freq(train.index)
            freq = inferred or CFG.FREQ
            future_idx = pd.date_range(origin, periods=forecast_horizon + 1, freq=freq)[1:]
            try:
                if model_name == "Prophet":
                    df = pd.DataFrame({"ds": future_idx})
                    yhat = fitted.predict(df)["yhat"].values
                    pred = pd.Series(yhat, index=future_idx)
                else:
                    pred = fitted.forecast(steps=forecast_horizon)
                    pred.index = future_idx
            except Exception:
                continue
            actual = s.reindex(future_idx)
            met = compute_metrics_df(actual, pred)
            met["origin"] = origin
            met["model"] = model_name
            rows.append(met)
            fcasts.append(
                pd.DataFrame({"date": future_idx, "yhat": pred.values, "y": actual.values, "origin": origin, "model": model_name})
            )
        if rows:
            metrics_df = pd.concat(rows, ignore_index=True)
            forecasts_df = pd.concat(fcasts, ignore_index=True)
            results[model_name] = CVResult(metrics=metrics_df, forecasts=forecasts_df)
    return results
