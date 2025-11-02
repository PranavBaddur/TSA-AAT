from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    COURSE: str = "Time Series Analysis"
    TEAM: tuple = (
        "Pranav Baddur",
        "Srinidhi S Mattur",
        "Sriharsha K",
        "Srujan BJ",
    )
    DATA_SOURCE_AGENCY: str = (
        "MOSPI (Ministry of Statistics & Programme Implementation)"
    )

    DATA_URL_OR_PATH: str = "data/source.csv"
    DATE_COLUMN: str = "date"
    CATEGORY_COLUMN: str = "sector"
    VALUE_COLUMN: str = "value"
    FREQ: str = "M"
    SDG_TAGS: str = (
        "SDG 8 – Decent Work & Economic Growth; "
        "SDG 9 – Industry, Innovation & Infrastructure; "
        "SDG 12 – Responsible Consumption & Production"
    )
    SERIES_UNITS: str = "Index (2011-12 = 100)"
    SEASONAL_PERIOD: int = 12
    FORECAST_HORIZON: int = 12
    VALIDATION_START_DATE: str = "2021-01-01"

    # Output directories
    OUTPUT_DIR: Path = Path("output")
    EDA_DIR: Path = OUTPUT_DIR / "eda"
    DECOMP_DIR: Path = OUTPUT_DIR / "decomposition"
    FORECASTS_DIR: Path = OUTPUT_DIR / "forecasts"
    METRICS_DIR: Path = OUTPUT_DIR / "metrics"
    REPORT_DIR: Path = OUTPUT_DIR / "report"


CFG = ProjectConfig()
