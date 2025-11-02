import sys
from pathlib import Path

# Ensure local src/ is importable when running from repo root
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
        comp_csv = run_pipeline()
        print(f"Done. Model comparison saved to: {comp_csv}")
        print(f"Report: {CFG.REPORT_DIR / 'report.pdf'}")
        print(f"Slides: {CFG.REPORT_DIR / 'slides.pptx'}")
    except FileNotFoundError as e:
        print(f"Data file not found: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Pipeline error: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
