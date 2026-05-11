"""livoxscanproc wrapper (v0.2 minimal) — orchestration only.

Contract:
- Single anchor: project_dir (contains stations.csv).
- Pipeline order is TOML stage table order.
- Fail-fast: any stage error terminates the run.
- Always creates project_dir/output; stage subdirs created only when output=true.
- Always overwrites outputs.
- Always writes project_dir/manifest.toml.
- Multiprocessing auto-enabled when len(stations_used) > 1, using (cpu_count-1) workers,
  for per-station stages only.
"""

from __future__ import annotations

import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

from lib import config as cfgmod
from lib import stations as stmod
from lib import parallel as pmod
from lib import manifest as mmod

# Core modules (existing project modules)
from lib import livox_import
from lib import geom_filters
from lib import transforms
from lib import registration
from lib import export_cloud
from lib import cloud_datatypes


PER_STATION_STAGES = {
    "import",
    "sor_filtering",
    "ror_filtering",
    "dbscan_filtering",
    "apply_station_poses",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="livoxscanproc")
    ap.add_argument("toml", help="Path to livoxscanproc TOML configuration.")
    return ap.parse_args()


def _short_err(e: Exception) -> str:
    s = str(e).strip()
    return s if len(s) <= 300 else (s[:297] + "...")


def main() -> int:
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    args = parse_args()
    cfg = cfgmod.load(args.toml)

    paths = cfg.paths
    paths.project_dir.mkdir(parents=True, exist_ok=True)
    paths.ensure_output_root()

    manifest = mmod.new_manifest(paths.project_dir, paths.output_root, paths.stations_csv)
    mmod.set_stage_list(
        manifest,
        [{"name": s.name, "enabled": s.enabled, "output": s.output} for s in cfg.stages_in_order],
    )

    stations_all: List[stmod.StationRecord] = []
    stations_used: List[stmod.StationRecord] = []
    scans_used_min: List[dict] = []

    clouds: Dict[str, cloud_datatypes.PointCloud] = {}
    merged_cloud: cloud_datatypes.PointCloud | None = None
    base_clouds: Dict[str, cloud_datatypes.PointCloud] | None = None
    node_poses: Dict[str, np.ndarray] | None = None

    try:
        stations_all = stmod.read_stations_csv(paths.stations_csv, paths.project_dir)
        stations_used = stmod.select_used(stations_all)
        if not stations_used:
            raise ValueError("No stations selected (use==true).")

        stmod.fail_if_missing_inputs(stations_used)

        manifest.inputs.stations_rows_total = len(stations_all)
        manifest.inputs.stations_rows_used = len(stations_used)

        scans_used_min = [{"scan_id": r.station_id, "source_file": str(r.source_path)} for r in stations_used]

        # Strict pose preflight
        st_pose = cfg.stage("apply_station_poses")
        if st_pose is not None and st_pose.enabled:
            stmod.fail_if_missing_pose_fields(stations_used)

        # Multiprocessing policy
        use_mp = len(stations_used) > 1
        n_workers = pmod.default_worker_count() if use_mp else 1

        for stage in cfg.stages_in_order:
            if not stage.enabled:
                continue

            stage_name = stage.name
            stage_params = stage.params

            stage_out_dir: Path | None = None
            if stage.output:
                stage_out_dir = paths.ensure_stage_dir(stage_name)

            if stage_name in PER_STATION_STAGES:
                # per-station dispatcher inputs: (stage_name, stage_params, station_record, cloud_in)
                task_args = [(stage_name, stage_params, r, clouds.get(r.station_id)) for r in stations_used]

                if use_mp:
                    results = pmod.parallel_map(_per_station_dispatch, task_args, n_workers=n_workers)
                else:
                    results = [_per_station_dispatch(a) for a in task_args]

                for sid, cloud in results:
                    clouds[sid] = cloud
                
                if stage_name == "apply_station_poses":
                    # Freeze station-posed clouds as immutable base for subsequent registration stages.
                    base_clouds = {sid: clouds[sid] for sid in clouds.keys()}

                    # Initialize node poses (scan -> global). Immediately after station posing,
                    # base clouds are already expressed in the global ENU frame, so identity is valid.
                    node_poses = {sid: np.eye(4, dtype=np.float64) for sid in clouds.keys()}
                
                if stage_out_dir is not None:
                    for sid, cloud in results:
                        out_path = stage_out_dir / f"{sid}.csv"
                        export_cloud.export_csv(cloud, out_path)

            else:
                ordered_ids = [r.station_id for r in stations_used]

                # Prefer immutable base clouds + explicit node pose priors when available.
                if base_clouds is not None and node_poses is not None:
                    ordered_clouds = [base_clouds[sid] for sid in ordered_ids]
                    ordered_init = [node_poses[sid] for sid in ordered_ids]
                else:
                    ordered_clouds = [clouds[sid] for sid in ordered_ids]
                    ordered_init = None

                if stage_name == "ICP_coarse_sequential_registration":
                    # Coarse pass: intended to tolerate meter-scale translation errors.
                    # Defaults are conservative for rough priors: point-to-point + coarse voxel.
                    icp_method = str(stage_params.get("icp_method", "point_to_point"))
                    icp_thresh = float(stage_params.get("icp_threshold", 2.0))
                    icp_max_iter = int(stage_params.get("icp_max_iter", 80))
                    icp_voxel = float(stage_params.get("icp_downsample_voxel_m", 0.25))
                    down_voxel = None if icp_voxel <= 0 else icp_voxel
                    accum_voxel = float(stage_params.get("accum_merge_voxel_m", icp_voxel))
                    accum_merge_voxel_m = None if accum_voxel <= 0 else accum_voxel

                    min_fitness = float(stage_params.get("min_fitness", 0.0))
                    max_rmse_val = stage_params.get("max_inlier_rmse", None)
                    max_inlier_rmse = None if max_rmse_val is None else float(max_rmse_val)

                    reg_clouds, Ts, _infos = registration.register_scans_sequential(
                        ordered_clouds,
                        method=icp_method,
                        max_correspondence_dist_m=icp_thresh,
                        max_iterations=icp_max_iter,
                        downsample_voxel_m=down_voxel,
                        init_node_poses=ordered_init,
                        accum_merge_voxel_m=accum_merge_voxel_m,
                        min_fitness=min_fitness,
                        max_inlier_rmse=max_inlier_rmse,
                    )

                    for sid, c, T in zip(ordered_ids, reg_clouds, Ts):
                        clouds[sid] = c
                        if node_poses is not None:
                            node_poses[sid] = T

                    if stage_out_dir is not None:
                        for r in stations_used:
                            export_cloud.export_csv(clouds[r.station_id], stage_out_dir / f"{r.station_id}.csv")

                elif stage_name == "ICP_sequential_registration":
                    # Fine pass: assumes clouds are already close; point-to-plane is usually best here.
                    icp_method = str(stage_params.get("icp_method", "point_to_plane"))
                    icp_thresh = float(stage_params.get("icp_threshold", 0.10))
                    icp_max_iter = int(stage_params.get("icp_max_iter", 50))
                    icp_voxel = float(stage_params.get("icp_downsample_voxel_m", 0.05))
                    down_voxel = None if icp_voxel <= 0 else icp_voxel
                    accum_voxel = float(stage_params.get("accum_merge_voxel_m", icp_voxel))
                    accum_merge_voxel_m = None if accum_voxel <= 0 else accum_voxel

                    min_fitness = float(stage_params.get("min_fitness", 0.0))
                    max_rmse_val = stage_params.get("max_inlier_rmse", None)
                    max_inlier_rmse = None if max_rmse_val is None else float(max_rmse_val)

                    reg_clouds, Ts, _infos = registration.register_scans_sequential(
                        ordered_clouds,
                        method=icp_method,
                        max_correspondence_dist_m=icp_thresh,
                        max_iterations=icp_max_iter,
                        downsample_voxel_m=down_voxel,
                        init_node_poses=ordered_init,
                        accum_merge_voxel_m=accum_merge_voxel_m,
                        min_fitness=min_fitness,
                        max_inlier_rmse=max_inlier_rmse,
                    )

                    for sid, c, T in zip(ordered_ids, reg_clouds, Ts):
                        clouds[sid] = c
                        if node_poses is not None:
                            node_poses[sid] = T

                    if stage_out_dir is not None:
                        for r in stations_used:
                            export_cloud.export_csv(clouds[r.station_id], stage_out_dir / f"{r.station_id}.csv")

                elif stage_name == "global_pose_graph_registration":
                    # Global multiway: expose the key knobs so rough priors can still form edges.
                    constraints = str(stage_params.get("constraints", "icp"))
                    icp_method = str(stage_params.get("icp_method", "point_to_plane"))
                    icp_thresh = float(stage_params.get("pose_graph_max_correspondence_distance", 0.10))
                    icp_max_iter = int(stage_params.get("icp_max_iter", 50))
                    icp_voxel = float(stage_params.get("icp_downsample_voxel_m", 0.05))
                    down_voxel = None if icp_voxel <= 0 else icp_voxel
                    adjacent_only = bool(stage_params.get("adjacent_only", False))
                    min_edge_fitness = float(stage_params.get("min_edge_fitness", 0.0))
                    max_edge_rmse_val = stage_params.get("max_edge_inlier_rmse", None)
                    max_edge_inlier_rmse = None if max_edge_rmse_val is None else float(max_edge_rmse_val)

                    reg_clouds, Ts, _report = registration.global_pose_graph_registration(
                        ordered_clouds,
                        constraints=constraints,
                        icp_method=icp_method,
                        icp_max_correspondence_dist_m=icp_thresh,
                        icp_max_iterations=icp_max_iter,
                        icp_downsample_voxel_m=down_voxel,
                        adjacent_only=adjacent_only,
                        init_node_poses=ordered_init,
                        min_edge_fitness=min_edge_fitness,
                        max_edge_inlier_rmse=max_edge_inlier_rmse,
                    )

                    for sid, c, T in zip(ordered_ids, reg_clouds, Ts):
                        clouds[sid] = c
                        if node_poses is not None:
                            node_poses[sid] = T

                    if stage_out_dir is not None:
                        for r in stations_used:
                            export_cloud.export_csv(clouds[r.station_id], stage_out_dir / f"{r.station_id}.csv")

                elif stage_name == "apply_true_north_rotation":
                    theta = float(stage_params.get("northing_offset_deg", 0.0))
                    Rz = transforms.z_rotation_deg(theta)
                    for r in stations_used:
                        clouds[r.station_id], _R = transforms.apply_rigid_transform(
                            clouds[r.station_id],
                            R=Rz,
                            scanner_xyz=(0.0, 0.0, 0.0),
                            label="apply_true_north_rotation",
                            params={"northing_offset_deg": theta},
                        )

                    if stage_out_dir is not None:
                        for r in stations_used:
                            export_cloud.export_csv(clouds[r.station_id], stage_out_dir / f"{r.station_id}.csv")

                elif stage_name == "merge_fusion":
                    voxel = float(stage_params.get("voxel_size_m", 0.0))
                    voxel_size = None if voxel <= 0 else voxel
                    merged_cloud = registration.merge_pointclouds_preserve_attrs(
                        ordered_clouds,
                        voxel_size_m=voxel_size,
                        add_source_id=True,
                    )
                    if stage_out_dir is not None:
                        export_cloud.export_csv(merged_cloud, stage_out_dir / "merged.csv")

                elif stage_name == "export":
                    if stage_out_dir is not None:
                        if merged_cloud is not None:
                            export_cloud.export_csv(merged_cloud, stage_out_dir / "final_merged.csv")
                        else:
                            for r in stations_used:
                                export_cloud.export_csv(clouds[r.station_id], stage_out_dir / f"{r.station_id}.csv")

                else:
                    raise RuntimeError(f"Unknown dataset-level stage: {stage_name}")

        manifest.run.status = "success"
        mmod.set_scans_used(manifest, scans_used_min, status="success")

    except Exception as e:
        manifest.run.status = "failed"
        manifest.run.error_message = _short_err(e)
        manifest.run.failed_stage = ""  # optional: populate with explicit stage attribution later
        mmod.set_scans_used(manifest, scans_used_min, status="failed", error_message=_short_err(e))
        raise

    finally:
        mmod.write_manifest_toml(manifest, paths.manifest_path)

    return 0


def _per_station_dispatch(args: Tuple[str, dict, stmod.StationRecord, cloud_datatypes.PointCloud | None]) -> Tuple[str, cloud_datatypes.PointCloud]:
    stage_name, params, rec, cloud_in = args
    sid = rec.station_id

    if stage_name == "import":
        # Map minimal TOML fields to livox_import.read_livox_csv signature
        read_mode = params.get("read_mode", "whole")
        if read_mode not in {"whole", "chunked"}:
            raise ValueError("import.read_mode must be 'whole' or 'chunked'")

        chunksize_rows = int(params.get("chunksize_rows", 0))
        chunksize = None if read_mode == "whole" else (chunksize_rows if chunksize_rows > 0 else 500000)

        cloud = livox_import.read_livox_csv(
            rec.source_path,
            drop_zero_returns=bool(params.get("drop_zero_returns", True)),
            min_range_m=float(params.get("min_range_m", 0.0)),
            max_range_m=float(params.get("max_range_m", 50.0)),
            chunksize=chunksize,
            meta={"stationID": sid},
        )
        return sid, cloud

    if cloud_in is None:
        raise RuntimeError(f"Stage {stage_name} requires prior cloud, but none exists for stationID={sid}.")

    if stage_name == "sor_filtering":
        pc_out, _kept = geom_filters.statistical_outlier_removal(
            cloud_in,
            nb_neighbors=int(params.get("sor_nb_neighbors", 20)),
            std_ratio=float(params.get("sor_std_ratio", 2.0)),
        )
        return sid, pc_out

    if stage_name == "ror_filtering":
        pc_out, _kept = geom_filters.radius_outlier_removal(
            cloud_in,
            radius_m=float(params.get("ror_radius_m", 0.05)),
            min_neighbors=int(params.get("ror_min_neighbors", 5)),
        )
        return sid, pc_out

    if stage_name == "dbscan_filtering":
        eps = float(params.get("dbscan_eps", 0.05))
        min_pts = int(params.get("dbscan_min_points", 5))
        keep_largest = bool(params.get("dbscan_keep_largest", True))

        if not keep_largest:
            pc_out, _kept = geom_filters.dbscan_filter(
                cloud_in,
                eps_m=eps,
                min_points=min_pts,
            )
            return sid, pc_out

        # keep_largest: implement here (core geom_filters currently keeps all clusters)
        pcd = cloud_datatypes.to_open3d(cloud_in)
        import numpy as np
        labels = np.asarray(
            pcd.cluster_dbscan(eps=float(eps), min_points=int(min_pts), print_progress=False),
            dtype=np.int64,
        )
        # Exclude noise (-1)
        mask = labels != -1
        if not mask.any():
            # no clusters; return empty selection
            kept_idx = np.array([], dtype=np.int64)
        else:
            # pick largest cluster id
            labs = labels[mask]
            # counts per label
            unique, counts = np.unique(labs, return_counts=True)
            largest_label = unique[int(np.argmax(counts))]
            kept_idx = np.nonzero(labels == largest_label)[0].astype(np.int64)

        pc_out = cloud_datatypes.select_points(cloud_in, kept_idx)
        return sid, pc_out

    if stage_name == "apply_station_poses":
        yaw_input_convention = str(params.get("yaw_input_convention", "compass_360"))

        pc_out, _R = transforms.apply_yaw_pitch_roll_deg(
            cloud_in,
            yaw_deg=float(rec.yaw_deg),
            pitch_deg=float(rec.pitch_deg),
            roll_deg=float(rec.roll_deg),
            scanner_xyz=(float(rec.x), float(rec.y), float(rec.z)),
            yaw_convention="compass",
            yaw_input_convention=yaw_input_convention,
        )
        return sid, pc_out

    raise RuntimeError(f"Unknown per-station stage: {stage_name}")


if __name__ == "__main__":
    raise SystemExit(main())
