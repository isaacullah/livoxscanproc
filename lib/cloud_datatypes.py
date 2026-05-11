from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from typing import Dict, Optional, Any, Tuple, Union

# Canonical internal types
COORD_DTYPE = np.float32
REFLECT_DTYPE = np.uint8
TAG_DTYPE = np.uint8
TS_DTYPE = np.int64

@dataclass
class PointCloud:
    """
    Minimal, explicit Cloud dataclass for the pipeline.
    - points: (N,3) float32
    - reflectivity: (N,) uint8
    - timestamp: (N,) int64
    - tag: (N,) uint8
    - attrs: optional dict of additional small arrays (kept as numpy arrays)
    - meta: small dict for provenance (strings, numbers)
    """
    points: np.ndarray                     # shape (N,3), dtype float32
    reflectivity: np.ndarray               # shape (N,), dtype uint8
    timestamp: np.ndarray                  # shape (N,), dtype int64
    tag: np.ndarray                        # shape (N,), dtype uint8
    attrs: Dict[str, np.ndarray] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Basic validation (modest, informative)
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError("points must be shape (N,3)")
        n = self.points.shape[0]
        for name, arr in (("reflectivity", self.reflectivity),
                          ("timestamp", self.timestamp),
                          ("tag", self.tag)):
            if arr is None:
                raise ValueError(f"{name} must be provided as a numpy array")
            if arr.shape[0] != n:
                raise ValueError(f"{name} length {arr.shape[0]} mismatches points length {n}")

        # enforce dtypes (coerce if needed to keep contract)
        if self.points.dtype != COORD_DTYPE:
            self.points = self.points.astype(COORD_DTYPE, copy=False)
        if self.reflectivity.dtype != REFLECT_DTYPE:
            self.reflectivity = self.reflectivity.astype(REFLECT_DTYPE, copy=False)
        if self.tag.dtype != TAG_DTYPE:
            self.tag = self.tag.astype(TAG_DTYPE, copy=False)
        if self.timestamp.dtype != TS_DTYPE:
            self.timestamp = self.timestamp.astype(TS_DTYPE, copy=False)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a pandas DataFrame with the canonical raw columns plus any attrs."""
        df = pd.DataFrame({
            "Timestamp": self.timestamp,
            "X": self.points[:, 0],
            "Y": self.points[:, 1],
            "Z": self.points[:, 2],
            "Reflectivity": self.reflectivity,
            "Tag": self.tag
        })
        for k, v in self.attrs.items():
            # ensure length match; represent other attrs as columns where possible
            if v.shape[0] == df.shape[0]:
                df[k] = v
        return df

# Helper: convert validated livox dataframe -> PointCloud
def df_to_pointcloud(df: pd.DataFrame, meta: Optional[Dict]=None) -> PointCloud:
    """
    Convert a pandas DataFrame with at least the canonical columns into a PointCloud.
    Assumes df already validated for presence of required columns and basic numeric coercion.
    """
    # Use copy to ensure contiguous arrays and avoid holding on to pandas internals
    x = df["X"].to_numpy(dtype=COORD_DTYPE, copy=True)
    y = df["Y"].to_numpy(dtype=COORD_DTYPE, copy=True)
    z = df["Z"].to_numpy(dtype=COORD_DTYPE, copy=True)
    points = np.stack((x, y, z), axis=1)  # shape (N,3), float32

    refl = df["Reflectivity"].to_numpy(dtype=REFLECT_DTYPE, copy=True)
    tag = df["Tag"].to_numpy(dtype=TAG_DTYPE, copy=True)
    ts = df["Timestamp"].to_numpy(dtype=TS_DTYPE, copy=True)

    # capture other simple numeric columns into attrs
    reserved = {"Timestamp", "X", "Y", "Z", "Reflectivity", "Tag"}
    attrs = {}
    for col in df.columns:
        if col in reserved:
            continue
        arr = df[col].to_numpy()
        if arr.shape[0] == points.shape[0]:
            attrs[col] = arr  # keep original dtype; caller can coerce if desired

    return PointCloud(points=points, reflectivity=refl, timestamp=ts, tag=tag, attrs=attrs, meta=meta or {})

def to_open3d(pc: "PointCloud"):
    """
    Convert PointCloud.points to an Open3D geometry.PointCloud.

    Notes
    -----
    - This only transfers XYZ coordinates.
    - Attributes (timestamp, reflectivity, tag, attrs, meta) remain in the dataclass.
    """
    try:
        import open3d as o3d
    except ImportError as e:
        raise ImportError(
            "open3d is required for geometric filtering/registration. "
            "Install it (e.g., pip install open3d) and retry."
        ) from e

    pcd = o3d.geometry.PointCloud()
    # Open3D expects float64 internally; it will typically copy.
    pcd.points = o3d.utility.Vector3dVector(pc.points.astype(np.float64, copy=False))
    return pcd


def select_points(
    pc: "PointCloud",
    selection: Union[np.ndarray, list],
    *,
    invert: bool = False,
    meta_update: dict | None = None
) -> "PointCloud":
    """
    Select a subset of points and all per-point arrays consistently.

    Parameters
    ----------
    selection : np.ndarray | list
        Either:
          - a boolean mask of shape (N,)
          - a 1D integer index array/list of kept indices
    invert : bool
        If True, invert the selection (drop where selection is True).
    meta_update : dict | None
        Optional dict merged into returned PointCloud.meta.

    Returns
    -------
    PointCloud
        New PointCloud containing only selected points and attributes.
    """
    n = pc.points.shape[0]
    sel = np.asarray(selection)

    if sel.dtype == bool:
        if sel.shape[0] != n:
            raise ValueError(f"Boolean mask length {sel.shape[0]} does not match N={n}")
        mask = ~sel if invert else sel
        idx = np.nonzero(mask)[0]
    else:
        # assume indices
        idx = sel.astype(np.int64, copy=False)
        if idx.ndim != 1:
            raise ValueError("Index selection must be 1D")
        if invert:
            keep = np.ones(n, dtype=bool)
            keep[idx] = False
            idx = np.nonzero(keep)[0]

    new_attrs = {}
    for k, v in pc.attrs.items():
        arr = np.asarray(v)
        if arr.shape[0] == n:
            new_attrs[k] = arr[idx]
        else:
            # Leave mismatched-length attrs untouched (rare; but keep behavior explicit)
            new_attrs[k] = arr

    new_meta = dict(pc.meta)
    if meta_update:
        new_meta.update(meta_update)

    return PointCloud(
        points=pc.points[idx],
        reflectivity=pc.reflectivity[idx],
        timestamp=pc.timestamp[idx],
        tag=pc.tag[idx],
        attrs=new_attrs,
        meta=new_meta
    )


