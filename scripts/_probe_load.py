import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aat.data import load_data
from aat.config import CFG

df = load_data(CFG.DATA_URL_OR_PATH)
print("columns:", list(df.columns))
print(df.head(10).to_string(index=False))
