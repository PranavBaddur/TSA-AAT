import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aat.data import load_data, monthly_panel, impute_missing, split_by_sector
from aat.config import CFG

df = load_data(CFG.DATA_URL_OR_PATH)
df = monthly_panel(df)
df = impute_missing(df)
by = split_by_sector(df)

bad = []
for name, sd in by.items():
    s = sd.series
    n = int(s.isna().sum())
    if n > 0:
        bad.append((name, n, int(s.size)))
print("sectors_with_NaNs_count:", len(bad))
print("examples:", bad[:10])
