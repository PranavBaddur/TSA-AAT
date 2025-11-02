import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aat.config import CFG

path = CFG.DATA_URL_OR_PATH
raw = pd.read_csv(path, header=None, engine="python")
print("shape:", raw.shape)
print("first 15 col0:")
print(raw[0].head(15).to_string())
idxs = [i for i,v in enumerate(raw[0].astype(str).str.lower()) if ("2 digit" in v) or ("two digit" in v)]
print("hdr_idxs:", idxs[:5])
if idxs:
    hdr_idx = idxs[0]
    hdr = raw.iloc[hdr_idx].tolist()
    print("hdr0:", hdr[:20])
