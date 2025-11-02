from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from .config import CFG


@dataclass
class SectorData:
    name: str
    series: pd.Series  # indexed by monthly DatetimeIndex


def _try_parse_mospi_wide(path: str) -> Optional[pd.DataFrame]:
    try:
        raw = pd.read_csv(path, header=None, engine="python")
    except Exception:
        return None
    # Find header row that contains '2 Digit' (or 'Two digit')
    col0 = raw[0].astype(str)
    hdr_idx = None
    # Prefer exact '2 Digit' header row
    candidates = [i for i, v in enumerate(col0) if v.strip().lower() in ("2 digit", "2digit")]
    if not candidates:
        candidates = [i for i, v in enumerate(col0) if "2 digit" in v.strip().lower() or "two digit" in v.strip().lower()]
    if candidates:
        # choose the row with most non‑NaN entries (likely the actual header)
        hdr_idx = max(candidates, key=lambda i: raw.iloc[i].notna().sum())
    if hdr_idx is None:
        return None
    # Compose columns from header row, drop all-empty trailing columns
    hdr = raw.iloc[hdr_idx].tolist()
    # Remove trailing NaNs
    while len(hdr) > 0 and (hdr[-1] != hdr[-1] or str(hdr[-1]).strip() == ""):
        hdr.pop()
    if len(hdr) < 2:
        return None
    # Data starts after 'Weight' row if present
    start_idx = hdr_idx + 1
    # Skip a 'Weight' row if it appears right after header
    for j in range(start_idx, min(start_idx + 3, len(raw))):
        v = raw.iloc[j, 0]
        if isinstance(v, str) and v.strip().lower().startswith("weight"):
            start_idx = j + 1
            break
    data = raw.iloc[start_idx:, : len(hdr)].copy()
    data.columns = hdr
    # Rename first column to 'date'
    first_col = data.columns[0]
    data = data.rename(columns={first_col: "date"})
    # Drop all-empty rows and columns
    data = data.dropna(axis=0, how="all")
    data = data.dropna(axis=1, how="all")
    # Keep only date plus numeric/known sector columns
    # Melt to long format
    try:
        long = data.melt(id_vars=["date"], var_name="sector", value_name="value")
    except Exception:
        return None
    # Clean and parse
    long["date"] = (
        long["date"].astype(str).str.strip().str.replace("\u200b", "", regex=False)
    )
    # Common MOSPI month format like Apr'05
    # First, replace unicode apostrophes if any
    long["date"] = long["date"].str.replace("’", "'", regex=False)
    # Coerce to datetime
    long["date"] = pd.to_datetime(long["date"], errors="coerce", format="%b'%y")
    # If still NaT, try generic parse
    mask_nat = long["date"].isna()
    if mask_nat.any():
        long.loc[mask_nat, "date"] = pd.to_datetime(long.loc[mask_nat, "date"], errors="coerce")
    # Coerce numeric values
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    # Drop rows without date or value
    long = long.dropna(subset=["date", "value"]).copy()
    # Normalize sector to string
    long["sector"] = long["sector"].astype(str).str.strip()
    # Ensure monthly end frequency alignment later
    return long[["date", "sector", "value"]]


def load_data(path: str | None = None) -> pd.DataFrame:
    path = path or CFG.DATA_URL_OR_PATH
    try:
        df = pd.read_csv(path)
        # Normalize columns
        df = df.rename(
            columns={
                CFG.DATE_COLUMN: "date",
                CFG.CATEGORY_COLUMN: "sector",
                CFG.VALUE_COLUMN: "value",
            }
        )
        if not {"date", "sector", "value"}.issubset(df.columns):
            raise ValueError("structure_mismatch")
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).copy()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df
    except Exception as e:
        # Try MOSPI wide format parser as fallback
        wide = _try_parse_mospi_wide(path)
        if wide is None:
            # Re-raise with clearer message if it was a structure mismatch
            if str(e) == "structure_mismatch":
                raise ValueError("Missing required columns: {'sector', 'date', 'value'} and MOSPI wide format auto-detection failed")
            raise
        return wide


def monthly_panel(df: pd.DataFrame) -> pd.DataFrame:
    # Pivot to panel by sector with monthly frequency
    df = df.copy()
    df = df.set_index("date").sort_index()
    # Ensure monthly end frequency by default
    # We will reindex each sector to a complete monthly range
    sectors = []
    for name, g in df.groupby("sector"):
        g = g[["value"]].copy()
        start = g.index.min()
        end = g.index.max()
        full_idx = pd.period_range(start=start, end=end, freq=CFG.FREQ).to_timestamp()
        g = g.reindex(full_idx)
        g.index.name = "date"
        g["sector"] = name
        sectors.append(g)
    out = pd.concat(sectors).reset_index().rename(columns={"index": "date"})
    return out


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    # Sector-wise imputation: forward fill, then backfill, finally linear interpolate
    result = []
    for name, g in df.groupby("sector"):
        s = g.set_index("date")["value"].astype(float).sort_index()
        s = s.ffill().bfill()
        if s.isna().any():
            s = s.interpolate(method="time")
        g = s.to_frame("value")
        g["sector"] = name
        result.append(g)
    out = pd.concat(result).reset_index()
    return out


def split_by_sector(df: pd.DataFrame) -> Dict[str, SectorData]:
    d: Dict[str, SectorData] = {}
    for name, g in df.groupby("sector"):
        s = g.set_index("date")["value"].astype(float).sort_index()
        s.index = pd.DatetimeIndex(s.index, freq=None)
        # Keep native index; frequency handling is deferred to modeling/validation
        d[name] = SectorData(name=name, series=s)
    return d
