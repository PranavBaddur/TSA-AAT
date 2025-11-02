import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aat.data import load_data, monthly_panel, impute_missing
from aat.config import CFG

df = load_data(CFG.DATA_URL_OR_PATH)
df = monthly_panel(df)
mp = df.groupby('sector')['value'].apply(lambda s: (int(s.notna().sum()), int(s.isna().sum())))
print('after monthly_panel:')
print(mp.to_string())

df2 = impute_missing(df)
imp = df2.groupby('sector')['value'].apply(lambda s: (int(s.notna().sum()), int(s.isna().sum())))
print('after impute_missing:')
print(imp.to_string())
