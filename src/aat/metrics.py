from __future__ import annotations

import pandas as pd

from .utils import mae, rmse, mape, smape


def compute_metrics_df(y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "MAE": [mae(y_true, y_pred)],
            "RMSE": [rmse(y_true, y_pred)],
            "MAPE": [mape(y_true, y_pred)],
            "sMAPE": [smape(y_true, y_pred)],
        }
    )
