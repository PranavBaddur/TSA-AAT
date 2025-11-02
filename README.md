# Multi‑Sector Time‑Series AAT (Analytics & Advanced Time‑series)

This project implements a complete, reproducible pipeline for multi‑sector monthly time‑series analysis and forecasting aligned with the course and goals provided.

Inputs
- COURSE: Time Series Analysis
- Team Members: Pranav Baddur; Srinidhi S Mattur; Sriharsha K; Srujan BJ
- DATA_SOURCE_AGENCY: MOSPI (Ministry of Statistics & Programme Implementation)
- DATA_URL_OR_PATH: data/source.csv
- DATE_COLUMN: date
- CATEGORY_COLUMN: sector
- VALUE_COLUMN: value
- FREQ: M
- SDG_TAGS: SDG 8; SDG 9; SDG 12
- SERIES_UNITS: Index (2011-12 = 100)
- SEASONAL_PERIOD: 12
- FORECAST_HORIZON: 12
- VALIDATION_START_DATE: 2021-01-01

What it does
- Preprocessing: missing data handling, frequency alignment, variance checks
- Decomposition: additive vs multiplicative selection per sector
- Irregular component whiteness: Ljung–Box tests
- Stationarity: differencing suggestions (d, D) via ADF/seasonal checks
- Models: Holt‑Winters (ETS), SARIMA (grid with AIC), Fourier + ARIMA (K optimized)
- Validation: rolling‑origin evaluation (h=12)
- Metrics: MAE, RMSE, MAPE, sMAPE per sector/model
- Selection: best model per sector
- Outputs: plots, forecasts, model_comparison.csv, report.pdf, slides.pptx

Project layout
- `src/aat/` — core library modules
- `scripts/run_pipeline.py` — CLI to run end‑to‑end
- `data/source.csv` — input data (not included)
- `output/` — generated figures, metrics, forecasts, report & slides

Quick start
1) Create and activate a Python 3.10+ environment
2) Install dependencies
   - `pip install -r requirements.txt`
   - Prophet is optional; if available, the pipeline can use it. It is not installed by default due to heavy build. To enable: `pip install prophet` (or `pip install prophet torch` as needed on your platform). The pipeline will skip Prophet if not installed.
3) Add your data in `data/source.csv` with columns: `date, sector, value`
4) Run the pipeline
   - `python scripts/run_pipeline.py`

Input expectations
- `date`: parseable as a date/time (monthly). The pipeline will align to a monthly index and pad missing months per sector if needed.
- `sector`: string category indicating sector name/code
- `value`: numeric time‑series value (Index 2011‑12 = 100)

Key outputs (under `output/`)
- `eda/` sector‑wise EDA plots
- `decomposition/` per‑sector additive vs multiplicative plots
- `forecasts/` last‑origin forecast vs actual plots
- `metrics/` CSVs per sector and an aggregate `model_comparison.csv`
- `report/report.pdf` synthesized PDF report
- `report/slides.pptx` presentation slides

Notes
- If `data/source.csv` is missing or malformed, the CLI will print a helpful error.
- Grid search for SARIMA is intentionally constrained for performance. Adjust in `src/aat/models.py` if needed.
- The pipeline auto‑detects seasonal/level form for ETS and chooses multiplicative where variance scales with level.

License
- For course use. No license headers added.
