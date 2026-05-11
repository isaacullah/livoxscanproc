from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd


@dataclass
class StationRecord:
    station_id: str
    source_path: Path
    use: bool
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    roll_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    yaw_deg: Optional[float] = None


_REQUIRED = {"stationID", "filename", "use"}
_POSE_FIELDS = {"x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg"}


def _coerce_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    s = str(v).strip().lower()
    if s in {"true", "t", "1", "yes", "y"}:
        return True
    if s in {"false", "f", "0", "no", "n"}:
        return False
    raise ValueError(f"Cannot parse boolean value for 'use': {v!r}")


def read_stations_csv(path: Path, project_dir: Path) -> List[StationRecord]:
    """Read stations.csv.

    Notes
    -----
    - Accepts comma- or tab-delimited files via pandas' python engine.
    - filename must include an extension (documented contract).
    - relative filenames are resolved against project_dir.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"stations.csv not found: {path}")

    df = pd.read_csv(path, sep=None, engine="python")
    cols = set(df.columns)
    missing = _REQUIRED - cols
    if missing:
        raise ValueError(f"stations.csv missing required columns: {sorted(missing)}")

    out: List[StationRecord] = []
    for i, row in df.iterrows():
        sid = str(row["stationID"]).strip()
        fn = str(row["filename"]).strip()
        if not fn:
            raise ValueError(f"Row {i}: filename is empty")

        p = Path(fn)
        if p.suffix == "":
            raise ValueError(
                f"Row {i} (stationID={sid}): filename must include extension (e.g., .csv): {fn!r}"
            )
        if not p.is_absolute():
            p = project_dir / p
        use = _coerce_bool(row["use"])

        rec = StationRecord(station_id=sid, source_path=p, use=use)

        # pose fields if present
        for f in _POSE_FIELDS:
            if f in cols:
                val = row[f]
                if pd.isna(val):
                    setattr(rec, f, None)
                else:
                    try:
                        setattr(rec, f, float(val))
                    except Exception:
                        raise ValueError(f"Row {i} (stationID={sid}): pose field {f} not numeric: {val!r}")

        out.append(rec)

    return out


def select_used(records: List[StationRecord]) -> List[StationRecord]:
    return [r for r in records if r.use]


def fail_if_missing_inputs(records: List[StationRecord]) -> None:
    missing = [r for r in records if not r.source_path.exists()]
    if missing:
        msg = "\n".join([f"  - stationID={r.station_id}: {r.source_path}" for r in missing])
        raise FileNotFoundError(f"Missing input scan files for used stations:\n{msg}")


def fail_if_missing_pose_fields(records: List[StationRecord]) -> None:
    bad = []
    for r in records:
        for f in ("x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg"):
            if getattr(r, f) is None:
                bad.append((r.station_id, f))
    if bad:
        msg = "\n".join([f"  - stationID={sid}: missing {field}" for sid, field in bad])
        raise ValueError(f"apply_station_poses enabled but pose fields missing:\n{msg}")
