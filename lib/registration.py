"""
registration.py

Fine registration and merging/fusion for livoxscanproc.

Design goals
- Keep methods readable and explicit.
- Preserve per-point attributes (reflectivity, tag, timestamp, and pc.attrs arrays).
- Add per-point provenance attribute: pc.attrs["source_id"] indicating original scan index.
- Provide two registration paths:
    (A) Pairwise ICP (point-to-plane default) for fine alignment
    (B) Global multiway registration via Open3D pose graph optimization

Key functions
- pairwise_icp_registration(...)
- register_scans_sequential(...)
- build_pose_graph_and_optimize(...): global registration
- merge_pointclouds_preserve_attrs(...): concatenate or voxel-fuse while preserving attrs + adding source_id
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.cloud_datatypes import PointCloud, to_open3d, select_points

try:
    import open3d as o3d
except Exception:
    o3d = None


# ------------------------- small utilities -----------------------------

def _require_open3d():
    if o3d is None:
        raise ImportError(
            "Open3D is required for registration functions in lib/registration.py. "
            "Install it with `pip install open3d` or disable registration in the TOML."
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_history(meta: dict, record: dict) -> dict:
    out = dict(meta or {})
    hist = list(out.get("history", []))
    hist.append(record)
    out["history"] = hist
    return out


def _ensure_attrs_dict(pc: PointCloud) -> Dict[str, np.ndarray]:
    if pc.attrs is None:
        return {}
    return dict(pc.attrs)


def _ensure_source_id(pc: PointCloud, source_id: int) -> PointCloud:
    """
    Ensure pc.attrs["source_id"] exists and is length N.
    If it already exists, preserve it.
    """
    n = int(pc.points.shape[0])
    attrs = _ensure_attrs_dict(pc)
    if "source_id" in attrs:
        sid = np.asarray(attrs["source_id"])
        if sid.shape[0] != n:
            raise ValueError("Existing attrs['source_id'] length does not match points.")
        return pc
    attrs["source_id"] = np.full((n,), int(source_id), dtype=np.int32)
    return replace(pc, attrs=attrs)


def apply_transform_to_pointcloud(pc: PointCloud, T: np.ndarray) -> PointCloud:
    """
    Apply a 4x4 rigid transform to XYZ only. Per-point attributes are preserved.
    """
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("T must be 4x4")

    if pc.points.shape[0] == 0:
        return pc

    pts = pc.points.astype(np.float64)
    homog = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    pts2 = (homog @ T.T)[:, :3].astype(np.float32)

    meta = dict(pc.meta or {})
    meta = _append_history(meta, {
        "stage": "apply_transform",
        "utc": _utc_now(),
        "params": {"T": "4x4"},
        "n_in": int(pc.points.shape[0]),
        "n_out": int(pc.points.shape[0]),
        "note": "Applied rigid transform to XYZ only; attributes preserved.",
    })

    return PointCloud(
        points=pts2,
        timestamp=pc.timestamp,
        reflectivity=pc.reflectivity,
        tag=pc.tag,
        attrs=_ensure_attrs_dict(pc),
        meta=meta,
    )


# ---------------------- pairwise ICP registration ----------------------

def pairwise_icp_registration(
    source: PointCloud,
    target: PointCloud,
    *,
    method: str = "point_to_plane",
    max_correspondence_dist_m: float = 0.05,
    max_iterations: int = 50,
    downsample_voxel_m: Optional[float] = None,
    estimate_normals_radius_m: Optional[float] = None,
    init_T: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute rigid transform aligning source -> target using Open3D ICP.

    method: "point_to_plane" (default) or "point_to_point"

    init_T:
      Optional 4x4 initial guess mapping source -> target. If omitted, identity is used.
    """
    _require_open3d()

    if source.points.shape[0] == 0 or target.points.shape[0] == 0:
        return np.eye(4, dtype=np.float64), {
            "fitness": 0.0,
            "inlier_rmse": None,
            "method": method,
            "note": "Empty source or target; returning identity.",
            "timestamp_utc": _utc_now(),
        }

    src = to_open3d(source)
    tgt = to_open3d(target)

    # Optional downsample for speed/stability
    if downsample_voxel_m and downsample_voxel_m > 0:
        src = src.voxel_down_sample(voxel_size=float(downsample_voxel_m))
        tgt = tgt.voxel_down_sample(voxel_size=float(downsample_voxel_m))

    if method == "point_to_plane":
        if estimate_normals_radius_m is None:
            estimate_normals_radius_m = max(float(max_correspondence_dist_m) * 2.0, 0.05)
        rad = float(estimate_normals_radius_m)
        src.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=rad, max_nn=30))
        tgt.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=rad, max_nn=30))
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    elif method == "point_to_point":
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    else:
        raise ValueError("method must be 'point_to_plane' or 'point_to_point'")

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(max_iterations))

    if init_T is None:
        init = np.eye(4, dtype=np.float64)
        init_used = "identity"
    else:
        init = np.asarray(init_T, dtype=np.float64)
        if init.shape != (4, 4):
            raise ValueError("init_T must be 4x4")
        init_used = "provided"

    res = o3d.pipelines.registration.registration_icp(
        src, tgt,
        max_correspondence_distance=float(max_correspondence_dist_m),
        init=init,
        estimation_method=estimation,
        criteria=criteria,
    )

    T = np.asarray(res.transformation, dtype=np.float64)
    info = {
        "fitness": float(res.fitness),
        "inlier_rmse": float(res.inlier_rmse),
        "method": method,
        "max_correspondence_dist_m": float(max_correspondence_dist_m),
        "max_iterations": int(max_iterations),
        "init_used": init_used,
        "timestamp_utc": _utc_now(),
    }
    return T, info


def register_scans_sequential(
    pc_list,
    *,
    method: str = "point_to_plane",
    max_correspondence_dist_m: float = 0.05,
    max_iterations: int = 50,
    downsample_voxel_m: Optional[float] = 0.05,
    init_node_poses: Optional[Sequence[np.ndarray]] = None,
    # NEW: decouple accumulation voxel from ICP downsample voxel
    accum_merge_voxel_m: Optional[float] = None,
    # NEW: gating for accepting ICP updates
    min_fitness: float = 0.0,
    max_inlier_rmse: Optional[float] = None,
):
    """
    Sequentially register scans to a running accumulated target.

    If init_node_poses is provided, it must be a sequence of 4x4 transforms (length N)
    mapping scan_i -> global, used as ICP initial guesses.

    downsample_voxel_m:
      Voxel used ONLY for ICP correspondence search (speed/robustness).

    accum_merge_voxel_m:
      Voxel used ONLY to fuse the running accumulated model. If None, defaults to downsample_voxel_m.
      Setting this finer than downsample_voxel_m often prevents target drift/distortion.

    min_fitness / max_inlier_rmse:
      If ICP returns fitness < min_fitness or rmse > max_inlier_rmse (when provided),
      the update is rejected and we fall back to the prior transform (init guess).
    """
    _require_open3d()

    if len(pc_list) == 0:
        return [], [], []

    n = len(pc_list)
    if init_node_poses is not None and len(init_node_poses) != n:
        raise ValueError("init_node_poses must be length N (same as pc_list)")

    if accum_merge_voxel_m is None:
        accum_merge_voxel_m = downsample_voxel_m

    transformed: List[PointCloud] = []
    transforms: List[np.ndarray] = []
    infos: List[Dict[str, Any]] = []

    # Reference
    ref = _ensure_source_id(pc_list[0], 0)
    T0 = np.eye(4, dtype=np.float64) if init_node_poses is None else np.asarray(init_node_poses[0], dtype=np.float64)
    ref_t = apply_transform_to_pointcloud(ref, T0) if not np.allclose(T0, np.eye(4)) else ref

    transformed.append(ref_t)
    transforms.append(T0)
    infos.append({
        "method": "reference",
        "accepted": True,
        "fitness": None,
        "inlier_rmse": None,
        "timestamp_utc": _utc_now(),
    })

    accumulated = ref_t

    for i in range(1, n):
        src = _ensure_source_id(pc_list[i], i)
        init_T = None if init_node_poses is None else np.asarray(init_node_poses[i], dtype=np.float64)

        T_icp, info = pairwise_icp_registration(
            src, accumulated,
            method=method,
            max_correspondence_dist_m=max_correspondence_dist_m,
            max_iterations=max_iterations,
            downsample_voxel_m=downsample_voxel_m,
            init_T=init_T,
        )

        # Decide whether to accept ICP update
        fitness = info.get("fitness", 0.0)
        rmse = info.get("inlier_rmse", None)

        accepted = True
        if fitness is not None and float(fitness) < float(min_fitness):
            accepted = False
        if max_inlier_rmse is not None and rmse is not None and float(rmse) > float(max_inlier_rmse):
            accepted = False

        if accepted:
            T_use = T_icp
        else:
            # Fall back to the prior; if none, fall back to identity.
            if init_T is not None:
                T_use = init_T
            else:
                T_use = np.eye(4, dtype=np.float64)

        info["accepted"] = accepted
        info["used_prior_fallback"] = (not accepted)

        src_t = apply_transform_to_pointcloud(src, T_use)
        transformed.append(src_t)
        transforms.append(np.asarray(T_use, dtype=np.float64))
        infos.append(info)

        # IMPORTANT: fuse into accumulated using the (possibly finer) accumulation voxel
        accumulated = merge_pointclouds_preserve_attrs(
            [accumulated, src_t],
            voxel_size_m=accum_merge_voxel_m
        )

    return transformed, transforms, infos


# ---------------------- attribute-preserving merge/fusion ----------------------

def _mode_int(values: np.ndarray) -> int:
    # stable-ish mode: use bincount when possible
    v = values.astype(np.int64, copy=False)
    if v.size == 0:
        return 0
    vmin = v.min()
    if vmin < 0:
        v = v - vmin
        m = int(np.bincount(v).argmax() + vmin)
        return m
    return int(np.bincount(v).argmax())


def merge_pointclouds_preserve_attrs(
    pc_list: Sequence[PointCloud],
    *,
    voxel_size_m: Optional[float] = None,
    add_source_id: bool = True,
) -> PointCloud:
    """
    Merge point clouds into one while preserving per-point arrays.

    If voxel_size_m is None:
        - concatenate points and all per-point arrays (no reduction).
    If voxel_size_m is provided:
        - voxel-fuse by aggregating points and attributes per voxel.
          XYZ becomes centroid; reflectivity mean; timestamp mean; tag mode;
          attrs numeric mean, integer-like attrs mode.

    The output PointCloud keeps:
        - points
        - timestamp (if present in inputs; concatenated or aggregated)
        - reflectivity (same)
        - tag (same)
        - attrs (all keys unioned; missing values filled with sentinel/NaN)
        - adds attrs["source_id"] if add_source_id=True
    """
    if len(pc_list) == 0:
        return PointCloud(points=np.zeros((0, 3), dtype=np.float32),
                          timestamp=None, reflectivity=None, tag=None, attrs=None, meta={})

    pcs: List[PointCloud] = []
    for i, pc in enumerate(pc_list):
        if pc.points is None or pc.points.shape[0] == 0:
            continue
        pcs.append(_ensure_source_id(pc, i) if add_source_id else pc)

    if len(pcs) == 0:
        return PointCloud(points=np.zeros((0, 3), dtype=np.float32),
                          timestamp=None, reflectivity=None, tag=None, attrs=None, meta={})

    # Concatenate path (no reduction, preserves everything exactly)
    if voxel_size_m is None or voxel_size_m <= 0:
        pts = np.vstack([pc.points for pc in pcs]).astype(np.float32)

        # Optional arrays: timestamp, reflectivity, tag
        ts = None
        if any(pc.timestamp is not None for pc in pcs):
            ts_parts = []
            for pc in pcs:
                if pc.timestamp is None:
                    ts_parts.append(np.full((pc.points.shape[0],), np.nan, dtype=np.float64))
                else:
                    ts_parts.append(np.asarray(pc.timestamp))
            ts = np.concatenate(ts_parts)

        refl = None
        if any(pc.reflectivity is not None for pc in pcs):
            r_parts = []
            for pc in pcs:
                if pc.reflectivity is None:
                    r_parts.append(np.full((pc.points.shape[0],), np.nan, dtype=np.float32))
                else:
                    r_parts.append(np.asarray(pc.reflectivity))
            refl = np.concatenate(r_parts)

        tag = None
        if any(pc.tag is not None for pc in pcs):
            t_parts = []
            for pc in pcs:
                if pc.tag is None:
                    t_parts.append(np.full((pc.points.shape[0],), -1, dtype=np.int32))
                else:
                    t_parts.append(np.asarray(pc.tag))
            tag = np.concatenate(t_parts)

        # attrs union
        all_keys = set()
        for pc in pcs:
            if pc.attrs:
                all_keys |= set(pc.attrs.keys())

        attrs_out: Dict[str, np.ndarray] = {}
        for k in sorted(all_keys):
            parts = []
            for pc in pcs:
                n = pc.points.shape[0]
                if pc.attrs and k in pc.attrs:
                    arr = np.asarray(pc.attrs[k])
                    if arr.shape[0] != n:
                        raise ValueError(f"Attribute '{k}' length mismatch for a cloud.")
                    parts.append(arr)
                else:
                    # fill missing with NaN float (safe default for numeric attrs); int attrs should not be missing in practice
                    parts.append(np.full((n,), np.nan, dtype=np.float32))
            attrs_out[k] = np.concatenate(parts)

        meta = {"created_utc": _utc_now(), "fusion": {"method": "concatenate"}}
        return PointCloud(points=pts, timestamp=ts, reflectivity=refl, tag=tag, attrs=attrs_out, meta=meta)

    # Voxel-fuse path (reduces points, aggregates attrs)
    voxel = float(voxel_size_m)

    pts_all = np.vstack([pc.points for pc in pcs]).astype(np.float64)
    n_all = pts_all.shape[0]

    # Build per-point arrays aligned with pts_all
    def _concat_optional(getter, fill_value, dtype):
        parts = []
        for pc in pcs:
            n = pc.points.shape[0]
            arr = getter(pc)
            if arr is None:
                parts.append(np.full((n,), fill_value, dtype=dtype))
            else:
                parts.append(np.asarray(arr, dtype=dtype))
        return np.concatenate(parts)

    ts_all = _concat_optional(lambda pc: pc.timestamp, np.nan, np.float64)  # float for NaN
    refl_all = _concat_optional(lambda pc: pc.reflectivity, np.nan, np.float32)
    tag_all = _concat_optional(lambda pc: pc.tag, -1, np.int32)

    # attrs union, including source_id if present
    all_keys = set()
    for pc in pcs:
        if pc.attrs:
            all_keys |= set(pc.attrs.keys())

    attrs_all: Dict[str, np.ndarray] = {}
    for k in sorted(all_keys):
        parts = []
        for pc in pcs:
            n = pc.points.shape[0]
            if pc.attrs and k in pc.attrs:
                arr = np.asarray(pc.attrs[k])
                if arr.shape[0] != n:
                    raise ValueError(f"Attribute '{k}' length mismatch for a cloud.")
                parts.append(arr)
            else:
                parts.append(np.full((n,), np.nan, dtype=np.float32))
        attrs_all[k] = np.concatenate(parts)

    # Voxel keys
    keys = np.floor(pts_all / voxel).astype(np.int64)

    # Pack to 1D structured array for grouping (ensure 1D shape!)
    keys_view = keys.view([("x", np.int64), ("y", np.int64), ("z", np.int64)]).reshape(-1)

    # Sort by voxel key
    order = np.argsort(keys_view, kind="mergesort")
    keys_sorted = keys_view[order]
    assert keys_sorted.ndim == 1

    # Identify voxel groups
    change = np.ones((n_all,), dtype=bool)
    change[1:] = (keys_sorted[1:] != keys_sorted[:-1])
    group_starts = np.nonzero(change)[0]
    group_ends = np.r_[group_starts[1:], n_all]
    
    # Allocate outputs
    m = group_starts.shape[0]
    pts_out = np.zeros((m, 3), dtype=np.float64)
    ts_out = np.full((m,), np.nan, dtype=np.float64)
    refl_out = np.full((m,), np.nan, dtype=np.float32)
    tag_out = np.full((m,), -1, dtype=np.int32)
    attrs_out: Dict[str, np.ndarray] = {}

    # Prepare attrs outputs by dtype inference
    for k, arr in attrs_all.items():
        # If integer-like, store int32; else float32
        if np.issubdtype(arr.dtype, np.integer):
            attrs_out[k] = np.full((m,), -1, dtype=np.int32)
        else:
            attrs_out[k] = np.full((m,), np.nan, dtype=np.float32)

    # Aggregate per voxel
    for gi, (s, e) in enumerate(zip(group_starts, group_ends)):
        idx = order[s:e]
        pts_out[gi] = pts_all[idx].mean(axis=0)

        # timestamps: mean of finite values
        ts_vals = ts_all[idx]
        finite = np.isfinite(ts_vals)
        if finite.any():
            ts_out[gi] = float(ts_vals[finite].mean())

        # reflectivity: mean of finite values
        r_vals = refl_all[idx]
        finite_r = np.isfinite(r_vals)
        if finite_r.any():
            refl_out[gi] = float(r_vals[finite_r].mean())

        # tag: mode among valid (>=0)
        tg = tag_all[idx]
        valid_tg = tg[tg >= 0]
        if valid_tg.size > 0:
            tag_out[gi] = _mode_int(valid_tg)

        # attrs: numeric mean if float; mode if integer
        for k, arr in attrs_all.items():
            vals = arr[idx]
            if np.issubdtype(vals.dtype, np.integer):
                vv = vals[vals >= 0]
                if vv.size > 0:
                    attrs_out[k][gi] = _mode_int(vv)
            else:
                finite_v = np.isfinite(vals.astype(np.float64))
                if finite_v.any():
                    attrs_out[k][gi] = float(vals.astype(np.float64)[finite_v].mean())

    meta = {"created_utc": _utc_now(), "fusion": {"method": "voxel", "voxel_size_m": voxel}}
    return PointCloud(points=pts_out.astype(np.float32), timestamp=ts_out, reflectivity=refl_out, tag=tag_out, attrs=attrs_out, meta=meta)


# ---------------------- global multiway registration ----------------------

def _preprocess_for_features(
    pc: PointCloud,
    *,
    voxel_size_m: float,
) -> Tuple["o3d.geometry.PointCloud", "o3d.pipelines.registration.Feature"]:
    """
    Downsample, estimate normals, compute FPFH features.
    """
    _require_open3d()
    pcd = to_open3d(pc)
    pcd_ds = pcd.voxel_down_sample(voxel_size=float(voxel_size_m))

    # Normals radius heuristics
    radius_normal = float(voxel_size_m) * 2.0
    pcd_ds.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
    )

    radius_feature = float(voxel_size_m) * 5.0
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_ds,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100),
    )
    return pcd_ds, fpfh


def _coarse_align_feature_ransac(
    src_down, tgt_down, src_fpfh, tgt_fpfh,
    *,
    voxel_size_m: float,
) -> np.ndarray:
    _require_open3d()
    dist = float(voxel_size_m) * 1.5
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_down, tgt_down, src_fpfh, tgt_fpfh,
        mutual_filter=True,
        max_correspondence_distance=dist,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=4,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(50000, 1000),
    )
    return np.asarray(result.transformation, dtype=np.float64)


def _refine_icp(
    source: PointCloud,
    target: PointCloud,
    init_T: np.ndarray,
    *,
    method: str,
    max_correspondence_dist_m: float,
    max_iterations: int,
    downsample_voxel_m: Optional[float],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    _require_open3d()

    src = to_open3d(source)
    tgt = to_open3d(target)

    if downsample_voxel_m and downsample_voxel_m > 0:
        src = src.voxel_down_sample(float(downsample_voxel_m))
        tgt = tgt.voxel_down_sample(float(downsample_voxel_m))

    if method == "point_to_plane":
        rad = max(float(max_correspondence_dist_m) * 2.0, 0.05)
        src.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=rad, max_nn=30))
        tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=rad, max_nn=30))
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    else:
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(max_iterations))

    res = o3d.pipelines.registration.registration_icp(
        src, tgt,
        max_correspondence_distance=float(max_correspondence_dist_m),
        init=np.asarray(init_T, dtype=np.float64),
        estimation_method=estimation,
        criteria=criteria,
    )

    T = np.asarray(res.transformation, dtype=np.float64)
    info = {"fitness": float(res.fitness), "inlier_rmse": float(res.inlier_rmse), "timestamp_utc": _utc_now()}
    return T, info


def global_pose_graph_registration(
    pc_list: Sequence[PointCloud],
    *,
    constraints: str = "icp",
    feature_voxel_size_m: float = 0.10,
    icp_method: str = "point_to_plane",
    icp_max_correspondence_dist_m: float = 0.05,
    icp_max_iterations: int = 50,
    icp_downsample_voxel_m: Optional[float] = 0.05,
    adjacent_only: bool = False,
    min_edge_fitness: float = 0.0,
    max_edge_inlier_rmse: Optional[float] = None,
    init_node_poses: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[List[PointCloud], List[np.ndarray], Dict[str, Any]]:
    """
    Multiway registration via Open3D pose graph optimization.

    If init_node_poses is provided (length N, 4x4 each), it is used to:
      (a) initialize node poses, and
      (b) initialize ICP edge refinement for constraints="icp" using relative priors:
            Tji_init = inv(T_i_init) @ T_j_init
    """
    _require_open3d()
    n = len(pc_list)
    if n == 0:
        return [], [], {"status": "empty"}

    if init_node_poses is not None and len(init_node_poses) != n:
        raise ValueError("init_node_poses must be length N (same as pc_list)")

    pcs = [_ensure_source_id(pc, i) for i, pc in enumerate(pc_list)]

    # Pose graph: initialize nodes from priors if provided
    pg = o3d.pipelines.registration.PoseGraph()

    if init_node_poses is None:
        for _ in range(n):
            pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))
    else:
        for i in range(n):
            Ti = np.asarray(init_node_poses[i], dtype=np.float64)
            if Ti.shape != (4, 4):
                raise ValueError("Each init_node_pose must be 4x4")
            pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(Ti))

    edges_info: List[Dict[str, Any]] = []

    feats = None
    downs = None
    if constraints == "feature":
        feats = []
        downs = []
        for pc in pcs:
            d, f = _preprocess_for_features(pc, voxel_size_m=feature_voxel_size_m)
            downs.append(d)
            feats.append(f)

    def pairs():
        if adjacent_only:
            for i in range(n - 1):
                yield i, i + 1
        else:
            for i in range(n):
                for j in range(i + 1, n):
                    yield i, j

    for i, j in pairs():
        src = pcs[j]
        tgt = pcs[i]

        if constraints == "feature":
            init_T = _coarse_align_feature_ransac(
                downs[j], downs[i], feats[j], feats[i], voxel_size_m=feature_voxel_size_m
            )
        elif constraints == "icp":
            if init_node_poses is None:
                init_T = np.eye(4)
            else:
                Ti = np.asarray(init_node_poses[i], dtype=np.float64)
                Tj = np.asarray(init_node_poses[j], dtype=np.float64)
                init_T = np.linalg.inv(Ti) @ Tj  # map j -> i
        else:
            raise ValueError("constraints must be 'icp' or 'feature'")

        Tji, icp_info = _refine_icp(
            src, tgt, init_T,
            method=icp_method,
            max_correspondence_dist_m=icp_max_correspondence_dist_m,
            max_iterations=icp_max_iterations,
            downsample_voxel_m=icp_downsample_voxel_m,
        )
        
        # Edge quality gating: skip weak ICP constraints (prevents "small but harmful" global drift)
        f = icp_info.get("fitness", 0.0)
        e = icp_info.get("inlier_rmse", None)

        edge_ok = True
        if f is not None and float(f) < float(min_edge_fitness):
            edge_ok = False
        if max_edge_inlier_rmse is not None and e is not None and float(e) > float(max_edge_inlier_rmse):
            edge_ok = False

        if not edge_ok:
            edges_info.append({
                "i": i, "j": j,
                "fitness": float(f) if f is not None else None,
                "inlier_rmse": float(e) if e is not None else None,
                "uncertain": True,
                "skipped": True,
            })
            continue

        src_o3d = to_open3d(src)
        tgt_o3d = to_open3d(tgt)
        if icp_downsample_voxel_m and icp_downsample_voxel_m > 0:
            src_o3d = src_o3d.voxel_down_sample(float(icp_downsample_voxel_m))
            tgt_o3d = tgt_o3d.voxel_down_sample(float(icp_downsample_voxel_m))

        info_mat = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            src_o3d, tgt_o3d, float(icp_max_correspondence_dist_m), Tji
        )

        uncertain = (j != i + 1)
        pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(j, i, Tji, info_mat, uncertain=uncertain))
        edges_info.append({
            "i": i, "j": j,
            "fitness": icp_info["fitness"],
            "inlier_rmse": icp_info["inlier_rmse"],
            "uncertain": uncertain
        })

    # Global optimization
    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=float(icp_max_correspondence_dist_m),
        edge_prune_threshold=0.25,
        reference_node=0,
    )
    method = o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt()
    criteria = o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria()

    o3d.pipelines.registration.global_optimization(pg, method, criteria, option)

    # Extract transforms: Open3D stores pose in node.pose (global)
    transforms = [np.asarray(node.pose, dtype=np.float64) for node in pg.nodes[:n]]

    transformed_pcs = [apply_transform_to_pointcloud(pcs[i], transforms[i]) for i in range(n)]

    report = {
        "status": "ok",
        "constraints": constraints,
        "n_scans": n,
        "n_edges": len(pg.edges),
        "edges": edges_info[:50],  # keep report bounded
        "timestamp_utc": _utc_now(),
    }
    return transformed_pcs, transforms, report

