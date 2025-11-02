import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aat.config import CFG
from aat.data import load_data

df = load_data(CFG.DATA_URL_OR_PATH)
sectors = sorted(df["sector"].unique())
print("sector_count:", len(sectors))
print("sample_sectors:", sectors[:30])
