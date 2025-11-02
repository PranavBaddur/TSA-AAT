import sys
from pathlib import Path
import traceback

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aat.pipeline import run_pipeline
from aat.config import CFG
from aat.utils import ensure_dirs

def main():
    ensure_dirs([CFG.OUTPUT_DIR, CFG.EDA_DIR, CFG.DECOMP_DIR, CFG.FORECASTS_DIR, CFG.METRICS_DIR, CFG.REPORT_DIR])
    try:
        run_pipeline()
    except Exception:
        traceback.print_exc()

if __name__ == "__main__":
    main()
