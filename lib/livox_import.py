"""
livox_import.py

Read Livox-export CSVs and produce a canonical PointCloud dataclass.

Exports
-------
read_livox_csv(path, *, drop_zero_returns=True, max_range_m=50.0, min_range_m=0.0, chunksize=500000, meta=None)
    Read, validate, and prefilter a Livox CSV and return a PointCloud.
"""

from pathlib import Path
from typing import Optional, Union

import pandas as pd
import numpy as np
# Attempt to load Polars as a faster alternative to Pandas
try:
    import polars as pl
    _HAS_POLARS = True
except Exception:
    pl = None
    _HAS_POLARS = False

from lib.cloud_datatypes import df_to_pointcloud, PointCloud

REQUIRED_LIVOX_COLS = ['Timestamp', 'X', 'Y', 'Z', 'Reflectivity', 'Tag']

OPTIONAL_DISCRIM_COLS = ["Timestamp Type", "Data Type"]

def _read_livox_csv_polars(
    path: Path,
    *,
    usecols: list[str],
    drop_zero_returns: bool,
    min_range_m: float | None,
    max_range_m: float | None,
) -> pd.DataFrame:
    """
    Polars fast-path reader. Uses scan_csv for predicate/projection pushdown,
    filters non-point rows (Data Type=2, Timestamp Type=0), then returns a pandas
    DataFrame with only REQUIRED_LIVOX_COLS.
    """
    if not _HAS_POLARS:
        raise RuntimeError("polars not available")

    # We only need required columns plus discriminators for filtering.
    required = list(REQUIRED_LIVOX_COLS)
    discrim = [c for c in OPTIONAL_DISCRIM_COLS if c in usecols]
    cols = required + discrim

    # Lazy scan for pushdown filtering.
    ldf = pl.scan_csv(
        str(path),
        has_header=True,
        separator=",",
        columns=cols,
        # Important: header has whitespace before "Data Type" in some exports
        # Polars uses "skip_rows_after_header" etc; it does not have skipinitialspace,
        # so we normalize by trimming column names after collect (see below).
        # If your polars version supports "truncate_ragged_lines" or "ignore_errors",
        # keep strict here and rely on the Data Type filter to remove non-point rows.
    )

    # Polars will keep the literal column names. Your files sometimes have leading spaces
    # before "Data Type". Normalize by creating alias columns with stripped names.
    # This makes the filtering robust regardless of whitespace in the header.
    # We only do this for discriminator columns.
    existing_cols = set(ldf.columns)
    for c in discrim:
        if c not in existing_cols:
            # try to find a whitespace-variant match
            for cc in ldf.columns:
                if cc.strip() == c:
                    ldf = ldf.rename({cc: c})
                    break

    # Filter to point rows if discriminator columns are present.
    if "Data Type" in ldf.columns:
        ldf = ldf.filter(pl.col("Data Type") == 2)
    if "Timestamp Type" in ldf.columns:
        ldf = ldf.filter(pl.col("Timestamp Type") == 0)

    # Select only required cols before collecting (prevents discrims from propagating).
    ldf = ldf.select(required)

    # Cast strictly after the discriminator filter.
    ldf = ldf.with_columns([
        pl.col("Timestamp").cast(pl.Int64),
        pl.col("X").cast(pl.Float64),
        pl.col("Y").cast(pl.Float64),
        pl.col("Z").cast(pl.Float64),
        pl.col("Reflectivity").cast(pl.Int64),
        pl.col("Tag").cast(pl.Int64),
    ])

    df = ldf.collect(streaming=True)

    # Apply your existing prefilters (mirror pandas path exactly).
    if drop_zero_returns:
        df = df.filter(~((pl.col("X") == 0) & (pl.col("Y") == 0) & (pl.col("Z") == 0)))

    if (min_range_m is not None) or (max_range_m is not None):
        r2 = (pl.col("X") ** 2) + (pl.col("Y") ** 2) + (pl.col("Z") ** 2)
        if min_range_m is not None:
            df = df.filter(r2 >= (float(min_range_m) ** 2))
        if max_range_m is not None:
            df = df.filter(r2 <= (float(max_range_m) ** 2))

    # Convert to pandas for df_to_pointcloud (keeps downstream unchanged).
    # Use_arrow=False avoids optional dependency surprises.
    return df.to_pandas()

def read_livox_csv(
    path: Union[str, Path],
    *,
    drop_zero_returns: bool = True,
    min_range_m: float = 0.0,
    max_range_m: float = 50.0,
    chunksize: int | None = 500000,
    meta: Optional[dict] = None,
    engine: str = "auto",
    polars_streaming: bool = True,
) -> PointCloud:
    """
    Read a Livox-export CSV, apply simple prefilters, and return a PointCloud.

    Filters applied on import (scanner-local frame):
      1. Drop placeholder rows: X == 0 AND Y == 0 AND Z == 0
      2. Drop points with Euclidean range < min_range_m or > max_range_m

    Parameters
    ----------
    path : str | Path
        Path to the Livox CSV file.
    drop_zero_returns : bool
        Remove placeholder no-return rows (X==Y==Z==0).
    max_range_m : float | None
        Maximum allowed range from scanner origin (meters). If None, no maximum range filtering.
    min_range_m : float | None
        Minimum allowed range from scanner origin (meters). If None, no minimum range filtering.
    chunksize : int | None
        If set, read the CSV in chunks of this many rows and filter each chunk.
        If None, read whole file at once.
    meta : dict | None
        Optional metadata to attach to the returned PointCloud.meta.

    Returns
    -------
    PointCloud
        The canonical dataclass instance containing points, attributes, and meta.

    Raises
    ------
    ValueError
        If required columns are missing or numeric coercion fails.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    usecols = list(REQUIRED_LIVOX_COLS) + OPTIONAL_DISCRIM_COLS
    
    prefilter_meta = {
        "drop_zero_returns": drop_zero_returns,
        "min_range_m": min_range_m,
        "max_range_m": max_range_m,
        "chunksize": chunksize,
    }
    
    pc_meta = {
        "source_file": str(path),
        "prefilter": prefilter_meta,
        **(meta or {})
    }

    def _coerce_and_filter(df: pd.DataFrame) -> pd.DataFrame:
        # 1) Discriminator filter: keep only point records (Data Type=2, Timestamp Type=0).
        # Track how many rows are removed by this filter alone.
        n_in = len(df)
        dropped_nonpoint = 0

        if "Data Type" in df.columns:
            dt = pd.to_numeric(df["Data Type"], errors="coerce")
            df = df.loc[dt == 2]
        if "Timestamp Type" in df.columns:
            tt = pd.to_numeric(df["Timestamp Type"], errors="coerce")
            df = df.loc[tt == 0]

        dropped_nonpoint = n_in - len(df)

        # Drop discriminator columns immediately so they never propagate downstream.
        df = df.drop(columns=[c for c in ("Data Type", "Timestamp Type") if c in df.columns])

        # 2) Coerce required numeric columns (strict).
        for col in ["X", "Y", "Z", "Reflectivity"]:
            df[col] = pd.to_numeric(df[col], errors="raise")
        df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="raise")
        df["Tag"] = pd.to_numeric(df["Tag"], errors="raise")

        # 3) Drop placeholder no-return rows if requested.
        dropped_zero = 0
        if drop_zero_returns:
            mask_zero = (df["X"] == 0) & (df["Y"] == 0) & (df["Z"] == 0)
            dropped_zero = int(mask_zero.sum())
            if dropped_zero:
                df = df.loc[~mask_zero]

        # 4) Range-based filter.
        dropped_range = 0
        if (min_range_m is not None) or (max_range_m is not None):
            before_range = len(df)
            r2 = df["X"] ** 2 + df["Y"] ** 2 + df["Z"] ** 2

            if min_range_m is not None:
                df = df.loc[r2 >= (float(min_range_m) ** 2)]
            if max_range_m is not None:
                df = df.loc[r2 <= (float(max_range_m) ** 2)]

            dropped_range = before_range - len(df)

        # 5) Final sanity check.
        coords = df[["X", "Y", "Z"]].to_numpy()
        if not np.isfinite(coords).all():
            raise ValueError("Non-finite coordinate values detected after filtering.")

        # 6) Logging that is accurate about *why* rows were dropped.
        if dropped_nonpoint:
            print(f"[livox_import] Dropped {dropped_nonpoint} non-point rows (Timestamp Type/Data Type filter).")
        if dropped_zero:
            print(f"[livox_import] Dropped {dropped_zero} zero-return rows (X=Y=Z=0).")
        if dropped_range:
            print(f"[livox_import] Dropped {dropped_range} rows outside range limits.")

        return df.copy()
    engine_norm = str(engine).strip().lower()
    if engine_norm not in {"auto", "polars", "pandas"}:
        raise ValueError("engine must be one of: 'auto', 'polars', 'pandas'")

    if engine_norm in {"auto", "polars"} and _HAS_POLARS:
        try:
            # Polars path ignores chunksize (streaming is handled internally).
            df_polars = _read_livox_csv_polars(
                path,
                usecols=usecols,
                drop_zero_returns=drop_zero_returns,
                min_range_m=min_range_m,
                max_range_m=max_range_m,
            )
            # Optional: basic sanity check consistent with pandas path
            coords = df_polars[["X", "Y", "Z"]].to_numpy()
            if not np.isfinite(coords).all():
                raise ValueError("Non-finite coordinate values detected after filtering (polars path).")

            pc = df_to_pointcloud(df_polars, meta=pc_meta)
            pc.meta["import_engine"] = "polars"
            return pc

        except Exception as e:
            if engine_norm == "polars":
                # User demanded polars; surface the error
                raise
            # Auto mode: fall back to pandas and report why
            print(f"[livox_import] Polars import failed, falling back to pandas. Reason: {e!r}")
    # Read in chunked mode when requested
    if chunksize is not None:
        try:
            it = pd.read_csv(path, usecols=usecols, chunksize=chunksize, skipinitialspace=True, low_memory=False)
        except ValueError as e:
            raise ValueError(f"Livox CSV missing one or more required columns: {e}")

        parts = []
        for chunk in it:
            parts.append(_coerce_and_filter(chunk))

        if not parts:
            # empty or all-filtered file: return an empty PointCloud
            empty_df = pd.DataFrame(columns=REQUIRED_LIVOX_COLS)
            return df_to_pointcloud(empty_df, meta=pc_meta)

        df_all = pd.concat(parts, ignore_index=True)
        pc = df_to_pointcloud(df_all,  meta=pc_meta)
        pc.meta["import_engine"] = "pandas"
        return pc

    # Non-chunked path
    try:
        df = pd.read_csv(path, usecols=usecols, skipinitialspace=True, low_memory=False)
    except ValueError as e:
        raise ValueError(f"Livox CSV missing one or more required columns: {e}")

    df_filtered = _coerce_and_filter(df)
    pc = df_to_pointcloud(df_filtered,  meta=pc_meta)
    pc.meta["import_engine"] = "pandas"
    return pc

