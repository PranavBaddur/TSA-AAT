from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .config import CFG
from .utils import ensure_dirs
from .data import load_data, monthly_panel, impute_missing, split_by_sector
from .eda import variance_trend_heuristic, plot_eda_and_decomp, extract_irregular_and_test
from .stationarity import suggest_diffs
from .models import fit_ets, fit_sarima, fit_fourier_arima, maybe_fit_prophet
from .validation import rolling_origin_cv
from .metrics import compute_metrics_df
from .report import build_report, build_slides


def run_pipeline():
    ensure_dirs([CFG.OUTPUT_DIR, CFG.EDA_DIR, CFG.DECOMP_DIR, CFG.FORECASTS_DIR, CFG.METRICS_DIR, CFG.REPORT_DIR])

    # Load & preprocess
    df = load_data(CFG.DATA_URL_OR_PATH)
    df = monthly_panel(df)
    df = impute_missing(df)
    by_sector = split_by_sector(df)
    # Optional: restrict sectors via env var AAT_SECTORS="s1,s2,..."
    import os
    sectors_env = os.getenv("AAT_SECTORS")
    if sectors_env:
        allow = {s.strip() for s in sectors_env.split(",") if s.strip()}
        by_sector = {k: v for k, v in by_sector.items() if k in allow}

    comparison_rows = []
    per_sector_assets: Dict[str, Dict[str, Path]] = {}

    for name, sd in by_sector.items():
        s = sd.series
        seasonal_form = variance_trend_heuristic(s)
        plot_eda_and_decomp(name, s, seasonal_form)
        irregular, lb = extract_irregular_and_test(name, s, seasonal_form)
        d, D = suggest_diffs(s)

        # Define fitters for CV
        def fit_ets_wrap(ts):
            fm = fit_ets(ts, seasonal=seasonal_form)
            return fm.fitted, fm.params

        def fit_sarima_wrap(ts):
            fm = fit_sarima(ts, d=d, D=D)
            return fm.fitted, fm.params

        def fit_fourier_wrap(ts):
            fm = fit_fourier_arima(ts, d=d, D=D)
            return fm.fitted, fm.params

        fitters = {
            "ETS": fit_ets_wrap,
            "FourierARIMA": fit_fourier_wrap,
        }
        if os.getenv("AAT_SKIP_SARIMA", "0") != "1":
            fitters["SARIMA"] = fit_sarima_wrap

        # Prophet optional
        pmodel = maybe_fit_prophet(s)
        if pmodel is not None:
            def fit_prophet_wrap(ts):
                pm = maybe_fit_prophet(ts)
                return pm.fitted, pm.params
            fitters["Prophet"] = fit_prophet_wrap

        cv_results = rolling_origin_cv(s, fitters=fitters, forecast_horizon=CFG.FORECAST_HORIZON, start_date=CFG.VALIDATION_START_DATE)

        # Aggregate metrics across origins for each model
        agg_metrics = []
        for mname, res in cv_results.items():
            met = res.metrics
            g = met[["MAE", "RMSE", "MAPE", "sMAPE"]].mean().to_frame().T
            g["model"] = mname
            agg_metrics.append(g)
            # Save per‑model metrics/forecasts
            res.metrics.to_csv(CFG.METRICS_DIR / f"{name}_{mname}_metrics.csv", index=False)
            res.forecasts.to_csv(CFG.METRICS_DIR / f"{name}_{mname}_forecasts.csv", index=False)
        if not agg_metrics:
            continue
        agg = pd.concat(agg_metrics, ignore_index=True)
        # Choose best by sMAPE, then RMSE
        agg = agg.sort_values(["sMAPE", "RMSE"]).reset_index(drop=True)
        best_row = agg.iloc[0]

        comparison_rows.append(
            {
                "sector": name,
                "best_model": best_row["model"],
                "MAE": best_row["MAE"],
                "RMSE": best_row["RMSE"],
                "MAPE": best_row["MAPE"],
                "sMAPE": best_row["sMAPE"],
                "seasonal_form": seasonal_form,
                "d": d,
                "D": D,
            }
        )

        # Last‑origin forecast plot: pick best model's last forecast
        best_name = best_row["model"]
        fdf = cv_results[best_name].forecasts
        last_origin = fdf["origin"].max()
        last = fdf[fdf["origin"] == last_origin].copy()
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(10, 5))
        s.plot(label="Actual", color="black")
        last.set_index("date")["yhat"].plot(label=f"Forecast ({best_name})")
        plt.title(f"{name} — Forecast vs Actual (Last Origin)")
        plt.legend()
        outp = CFG.FORECASTS_DIR / f"{name}_forecast.png"
        fig.tight_layout()
        fig.savefig(outp, dpi=150, bbox_inches="tight")
        plt.close(fig)

        # Collect assets for report
        per_sector_assets[name] = {
            "eda": CFG.EDA_DIR / f"{name}_eda_decomp.png",
            "decomp": CFG.DECOMP_DIR / f"{name}_decomposition.png",
            "forecast": outp,
        }

    # Save comparison (ensure columns exist even if empty)
    base_cols = ["sector", "best_model", "MAE", "RMSE", "MAPE", "sMAPE", "seasonal_form", "d", "D"]
    comp_df = pd.DataFrame(comparison_rows, columns=base_cols)
    comp_csv = CFG.METRICS_DIR / "model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    # Build report & slides (guard for empty)
    try:
        build_report(summary_csv=comp_csv, per_sector_info=per_sector_assets)
    except Exception:
        pass
    try:
        build_slides(summary_csv=comp_csv, per_sector_info=per_sector_assets)
    except Exception:
        pass

    return comp_csv
