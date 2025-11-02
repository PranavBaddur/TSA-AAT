from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

from .config import CFG


def variance_trend_heuristic(s: pd.Series) -> str:
    # Decide additive vs multiplicative: if variance scales with level, choose multiplicative
    # Heuristic: compare CV in early vs late windows
    n = len(s.dropna())
    if n < 24:
        return "additive"
    k = n // 3
    early = s.iloc[:k]
    late = s.iloc[-k:]
    def cv(x):
        m = np.nanmean(x)
        sd = np.nanstd(x)
        if m == 0 or np.isnan(m):
            return np.inf
        return sd / abs(m)
    cv_increase = cv(late) - cv(early)
    return "multiplicative" if cv_increase > 0.05 else "additive"


def decompose_sector(s: pd.Series, model: str):
    result = seasonal_decompose(s, model=model, period=CFG.SEASONAL_PERIOD, two_sided=False)
    return result


def plot_eda_and_decomp(name: str, s: pd.Series, model: str) -> None:
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    s.plot(ax=axes[0, 0], title=f"{name} — Series ({CFG.SERIES_UNITS})")
    pd.plotting.autocorrelation_plot(s.dropna(), ax=axes[0, 1])
    axes[0, 1].set_title("Autocorrelation")

    # Decomposition
    try:
        dec = decompose_sector(s, model=model)
        dec.trend.plot(ax=axes[1, 0], title=f"Trend ({model})")
        dec.seasonal.plot(ax=axes[1, 1], title=f"Seasonal ({model})")
        fig.tight_layout()
    except Exception as e:
        axes[1, 0].text(0.1, 0.5, f"Decomposition failed: {e}")
        axes[1, 1].axis('off')
    fig.suptitle(f"{name} — EDA & Decomposition ({model})", y=1.02)
    fig.tight_layout()
    fig.savefig(CFG.EDA_DIR / f"{name}_eda_decomp.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def extract_irregular_and_test(name: str, s: pd.Series, model: str) -> Tuple[pd.Series, pd.DataFrame]:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    dec = decompose_sector(s, model=model)
    irregular = dec.resid
    # Ljung–Box tests at a few lags
    lags = [6, 12, 18, 24]
    lags = [l for l in lags if l < len(s)]
    lb = acorr_ljungbox(irregular.dropna(), lags=lags, return_df=True)
    lb.to_csv(CFG.DECOMP_DIR / f"{name}_ljungbox.csv", index=True)
    # Save decomposition plots too
    fig = dec.plot()
    fig.suptitle(f"{name} — Decomposition ({model})")
    fig.savefig(CFG.DECOMP_DIR / f"{name}_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return irregular, lb
