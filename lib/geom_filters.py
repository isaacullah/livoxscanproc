"""
geom_filters.py

Geometric filtering routines operating on the PointCloud dataclass, using Open3D as the backend.

Conventions
----------
- Functions return (pc_filtered, selection), where selection is either:
    - kept_indices (np.ndarray of int64), or
    - kept_mask (np.ndarray of bool)
  This module uses kept_indices for compactness and clarity.
- Each function writes a small provenance record into pc_filtered.meta["history"].
"""

from __future__ import annotations

from datetime import datetime, timezone
import numpy as np

from lib.cloud_datatypes import PointCloud, to_open3d, select_points


def _append_history(meta: dict, record: dict) -> dict:
    out = dict(meta)
    hist = list(out.get("history", []))
    hist.append(record)
    out["history"] = hist
    return out

def _print_removal_summary(stage: str, n_in: int, n_out: int, params: dict) -> None:
    removed = int(n_in - n_out)
    frac = (removed / n_in) if n_in else 0.0
    # Keep it single-line and grep-friendly
    print(f"[geom_filters] {stage}: kept {n_out}/{n_in} (removed {removed}, {frac:.3%}); params={params}")

def radius_outlier_removal(
    pc: PointCloud,
    *,
    radius_m: float,
    min_neighbors: int
) -> tuple[PointCloud, np.ndarray]:
    """
    Remove radius outliers using Open3D.

    Open3D behavior
    ---------------
    A point is kept if it has at least `min_neighbors` points within `radius_m`.

    Returns
    -------
    (pc_filtered, kept_indices)
    """
    if radius_m <= 0:
        raise ValueError("radius_m must be > 0")
    if min_neighbors < 1:
        raise ValueError("min_neighbors must be >= 1")
    if pc.points.shape[0] == 0:
        return pc, np.array([], dtype=np.int64)

    pcd = to_open3d(pc)
    # Open3D returns (filtered_pcd, indices_of_inliers)
    _, kept = pcd.remove_radius_outlier(nb_points=int(min_neighbors), radius=float(radius_m))
    kept_idx = np.asarray(kept, dtype=np.int64)

    removed = int(pc.points.shape[0] - kept_idx.shape[0])
    record = {
        "stage": "radius_outlier_removal",
        "utc": datetime.now(timezone.utc).isoformat(),
        "params": {"radius_m": float(radius_m), "min_neighbors": int(min_neighbors)},
        "n_in": int(pc.points.shape[0]),
        "n_out": int(kept_idx.shape[0]),
        "n_removed": removed,
        "removed_frac": (removed / pc.points.shape[0]) if pc.points.shape[0] else 0.0,
    }
    _print_removal_summary(
        "radius_outlier_removal",
        int(pc.points.shape[0]),
        int(kept_idx.shape[0]),
        {"radius_m": float(radius_m), "min_neighbors": int(min_neighbors)},
    )
    pc_filtered = select_points(pc, kept_idx, meta_update={"history": _append_history(pc.meta, record)["history"]})
    return pc_filtered, kept_idx


def statistical_outlier_removal(
    pc: PointCloud,
    *,
    nb_neighbors: int,
    std_ratio: float
) -> tuple[PointCloud, np.ndarray]:
    """
    Remove statistical outliers using Open3D.

    Open3D behavior
    ---------------
    Computes mean distance to k nearest neighbors; points with distances outside
    mean + std_ratio * std are removed.

    Returns
    -------
    (pc_filtered, kept_indices)
    """
    if nb_neighbors < 2:
        raise ValueError("nb_neighbors must be >= 2")
    if std_ratio <= 0:
        raise ValueError("std_ratio must be > 0")
    if pc.points.shape[0] == 0:
        return pc, np.array([], dtype=np.int64)

    pcd = to_open3d(pc)
    _, kept = pcd.remove_statistical_outlier(nb_neighbors=int(nb_neighbors), std_ratio=float(std_ratio))
    kept_idx = np.asarray(kept, dtype=np.int64)

    removed = int(pc.points.shape[0] - kept_idx.shape[0])
    record = {
        "stage": "statistical_outlier_removal",
        "utc": datetime.now(timezone.utc).isoformat(),
        "params": {"nb_neighbors": int(nb_neighbors), "std_ratio": float(std_ratio)},
        "n_in": int(pc.points.shape[0]),
        "n_out": int(kept_idx.shape[0]),
        "n_removed": removed,
        "removed_frac": (removed / pc.points.shape[0]) if pc.points.shape[0] else 0.0,
    }
    _print_removal_summary(
        "statistical_outlier_removal",
        int(pc.points.shape[0]),
        int(kept_idx.shape[0]),
        {"nb_neighbors": int(nb_neighbors), "std_ratio": float(std_ratio)},
    )
    pc_filtered = select_points(pc, kept_idx, meta_update={"history": _append_history(pc.meta, record)["history"]})
    return pc_filtered, kept_idx


def dbscan_filter(
    pc: PointCloud,
    *,
    eps_m: float,
    min_points: int
) -> tuple[PointCloud, np.ndarray]:
    """
    DBSCAN cluster-based filter using Open3D.

    Parameters
    ----------
    pc : PointCloud
        Input point cloud (scanner-local frame).
    eps_m : float
        Neighborhood radius (meters) used by DBSCAN.
    min_points : int
        Minimum number of points to form a cluster; points not assigned to
        any cluster are labeled as noise and removed.

    Returns
    -------
    (pc_filtered, kept_indices)
        pc_filtered is a PointCloud containing only the points assigned to clusters.
        kept_indices is a 1D int64 numpy array of kept indices (indices into the original pc).
    """
    if eps_m is None:
        raise ValueError("eps_m must be provided and > 0")
    if eps_m <= 0:
        raise ValueError("eps_m must be > 0")
    if min_points is None:
        raise ValueError("min_points must be provided and >= 1")
    if min_points < 1:
        raise ValueError("min_points must be >= 1")
    if pc.points.shape[0] == 0:
        return pc, np.array([], dtype=np.int64)

    # Convert to Open3D point cloud (this will raise a clear ImportError if open3d is missing)
    pcd = to_open3d(pc)

    # Open3D cluster_dbscan returns an integer label per point. Noise is labeled -1.
    labels = np.asarray(
        pcd.cluster_dbscan(eps=float(eps_m), min_points=int(min_points), print_progress=False),
        dtype=np.int64
    )

    # Keep points assigned to any cluster (label != -1)
    kept_mask = labels != -1
    kept_idx = np.nonzero(kept_mask)[0].astype(np.int64)

    removed = int(pc.points.shape[0] - kept_idx.shape[0])
    record = {
        "stage": "dbscan_filter",
        "utc": datetime.now(timezone.utc).isoformat(),
        "params": {"eps_m": float(eps_m), "min_points": int(min_points)},
        "n_in": int(pc.points.shape[0]),
        "n_out": int(kept_idx.shape[0]),
        "n_removed": removed,
        "removed_frac": (removed / pc.points.shape[0]) if pc.points.shape[0] else 0.0,
    }
    _print_removal_summary(
        "dbscan_filter",
        int(pc.points.shape[0]),
        int(kept_idx.shape[0]),
        {"eps_m": float(eps_m), "min_points": int(min_points)},
    )
    pc_filtered = select_points(pc, kept_idx, meta_update={"history": _append_history(pc.meta, record)["history"]})
    return pc_filtered, kept_idx

