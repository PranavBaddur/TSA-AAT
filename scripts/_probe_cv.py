import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aat.config import CFG
from aat.data import load_data, monthly_panel, impute_missing, split_by_sector
from aat.eda import variance_trend_heuristic
from aat.stationarity import suggest_diffs
from aat.models import fit_ets, fit_sarima, fit_fourier_arima
from aat.validation import rolling_origin_cv

df = load_data(CFG.DATA_URL_OR_PATH)
df = monthly_panel(df)
df = impute_missing(df)
by = split_by_sector(df)

name, sd = list(by.items())[0]
s = sd.series
seasonal_form = variance_trend_heuristic(s)
d, D = suggest_diffs(s)

def fit_ets_wrap(ts):
    return fit_ets(ts, seasonal=seasonal_form).fitted, {}
def fit_sarima_wrap(ts):
    return fit_sarima(ts, d=d, D=D).fitted, {}
def fit_fourier_wrap(ts):
    return fit_fourier_arima(ts, d=d, D=D).fitted, {}

fitters = {"ETS": fit_ets_wrap, "SARIMA": fit_sarima_wrap, "FourierARIMA": fit_fourier_wrap}
res = rolling_origin_cv(s, fitters=fitters)
for k,v in res.items():
    print(k, len(v.metrics), len(v.forecasts))
