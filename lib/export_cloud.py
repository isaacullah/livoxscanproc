"""
export_cloud.py

Export PointCloud dataclass to a small set of formats.

Supported:
- CSV (pandas; always available in this project)
- LAS (laspy; optional dependency, only required when exporting LAS)

Design goals
-----------
- Keep code simple and explicit.
- Do not import laspy at module import time.
- Fail gracefully with a clear message if LAS export is requested without laspy.
- Recommend exporting provenance/meta as a JSON sidecar (optional).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from lib.cloud_datatypes import PointCloud


def export_csv(
    pc: PointCloud,
    path: Union[str, Path],
    *,
    include_attrs: bool = True,
    float_format: Optional[str] = None,
) -> Path:
    """
    Export PointCloud to CSV.

    Columns written:
      Timestamp, X, Y, Z, Reflectivity, Tag
    plus any pc.attrs columns with matching length if include_attrs=True.

    Parameters
    ----------
    include_attrs : bool
        Include pc.attrs as additional columns where lengths match N.
    float_format : str | None
        Optional pandas float formatting string (e.g. '%.6f').

    Returns
    -------
    Path
        The written CSV path.
    """
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("export_csv: output path must end with .csv")

    df = pd.DataFrame({
        "Timestamp": pc.timestamp,
        "X": pc.points[:, 0],
        "Y": pc.points[:, 1],
        "Z": pc.points[:, 2],
        "Reflectivity": pc.reflectivity,
        "Tag": pc.tag,
    })

    if include_attrs:
        n = pc.points.shape[0]
        for k, v in pc.attrs.items():
            arr = np.asarray(v)
            if arr.shape[0] == n:
                df[k] = arr

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=float_format)
    return path


def export_las(
    pc: PointCloud,
    path: Union[str, Path],
    *,
    las_version: str = "1.2",
    point_format_id: int = 1,
    scale: float = 0.001,
    offset: Optional[tuple[float, float, float]] = None,
) -> Path:
    """
    Export PointCloud to LAS using laspy (optional dependency).

    Field mapping (initial, pragmatic):
      - X,Y,Z -> LAS coordinates
      - Reflectivity (0–255) -> intensity (uint16)
      - Timestamp (int64) -> gps_time (float64)
      - Tag (uint8) -> user_data (uint8)

    Notes
    -----
    - gps_time is float64; very large integer timestamps may lose 1-unit precision.
      If exact timestamp preservation becomes important, we can store it as an extra
      byte dimension (LAS 1.4) later.

    Dependency behavior
    -------------------
    - This function imports laspy only when called.
    - If laspy is not installed, raises ImportError with a clear message.

    Returns
    -------
    Path
        The written LAS path.
    """
    path = Path(path)
    if path.suffix.lower() != ".las":
        raise ValueError("export_las: output path must end with .las")

    try:
        import laspy
    except ImportError as e:
        raise ImportError(
            "LAS export requested but 'laspy' is not installed. "
            "Install it (e.g., pip install laspy) and retry."
        ) from e

    xyz = pc.points.astype(np.float64, copy=False)

    if xyz.size == 0:
        # Empty file: still write a valid LAS with header
        hdr = laspy.LasHeader(point_format=point_format_id, version=las_version)
        hdr.scales = np.array([scale, scale, scale], dtype=np.float64)
        hdr.offsets = np.array(offset or (0.0, 0.0, 0.0), dtype=np.float64)
        las = laspy.LasData(hdr)
        path.parent.mkdir(parents=True, exist_ok=True)
        las.write(path)
        return path

    if offset is None:
        mins = xyz.min(axis=0)
        offset = (float(mins[0]), float(mins[1]), float(mins[2]))

    hdr = laspy.LasHeader(point_format=point_format_id, version=las_version)
    hdr.scales = np.array([scale, scale, scale], dtype=np.float64)
    hdr.offsets = np.array(offset, dtype=np.float64)

    las = laspy.LasData(hdr)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]

    las.intensity = pc.reflectivity.astype(np.uint16, copy=False)
    las.user_data = pc.tag.astype(np.uint8, copy=False)

    # Timestamp -> gps_time (float64)
    las.gps_time = pc.timestamp.astype(np.float64, copy=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(path)
    return path

