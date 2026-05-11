"""
transforms.py

Rigid rotation/translation utilities for PointCloud.

Coordinate / angle conventions
------------------------------
- Right-handed coordinate system.
- Scanner (Livox) local axes are assumed to be:
    +X forward (out of scanner)
    +Y right
    +Z up

- Rotation matrices follow the standard right-handed mathematical convention:
    rot_x(a): rotate about +X by +a radians
    rot_y(a): rotate about +Y by +a radians
    rot_z(a): rotate about +Z by +a radians
  where positive angles are counterclockwise when looking from the positive axis
  toward the origin.

- Euler composition used here (intrinsic, local-axis semantics for scan posing):
      R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

  Given the scanner axes above, this corresponds to:
    yaw   about +Z (up)
    pitch about +Y (right)  -> positive pitch tilts the forward axis downward
    roll  about +X (forward)

Compass yaw policy (IMPORTANT)
------------------------------
Station yaw values are typically recorded as compass headings:
  heading_deg: 0° = North (+Y), 90° = East (+X), increasing clockwise.

By default, apply_yaw_pitch_roll_deg(...) interprets yaw_deg as such a compass heading
and converts internally to the mathematical yaw needed by rot_z(...) using:

  yaw_math_deg = 90° - heading_deg

If you ever need raw mathematical yaw instead, you may pass yaw_convention="math".
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Tuple

import numpy as np

from lib.cloud_datatypes import PointCloud


def _append_history(meta: dict, record: dict) -> dict:
    out = dict(meta)
    hist = list(out.get("history", []))
    hist.append(record)
    out["history"] = hist
    return out


def rot_x(roll_rad: float) -> np.ndarray:
    c = float(np.cos(roll_rad))
    s = float(np.sin(roll_rad))
    return np.array(
        [[1.0, 0.0, 0.0],
         [0.0, c, -s],
         [0.0, s,  c]],
        dtype=np.float64
    )


def rot_y(pitch_rad: float) -> np.ndarray:
    c = float(np.cos(pitch_rad))
    s = float(np.sin(pitch_rad))
    # Note: this convention makes positive pitch tilt +X (forward) toward -Z (down),
    # which matches your field meaning: "tilt down in the direction of yaw".
    return np.array(
        [[ c, 0.0, s],
         [0.0, 1.0, 0.0],
         [-s, 0.0, c]],
        dtype=np.float64
    )


def rot_z(yaw_rad: float) -> np.ndarray:
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    return np.array(
        [[c, -s, 0.0],
         [s,  c, 0.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64
    )

def normalize_compass_heading_deg(yaw_deg: float, convention: str) -> float:
    """
    Normalize yaw input into a compass heading in [0, 360).
    Standard Compass: 0=N, 90=E, 180=S, 270=W (Clockwise positive).
    convention:
      - "compass_360": already 0..360 (we still mod 360 for safety)
      - "compass_signed_180": -180..+180 (Witmotion-style; CW positive)
      - "math": treated separately by caller (returned unchanged)
    """
    conv = str(convention).strip().lower()
    y = float(yaw_deg)

    if conv in {"compass_360", "compass", "heading"}:
        # Standard 0-360, CW positive.
        return y % 360.0
    if conv in {"compass_signed_180", "signed_180", "signed"}:
        # Map [-180, 180] to [0, 360)
        return y % 360.0
    raise ValueError(f"Unknown yaw_input_convention={convention!r}")

def compass_heading_to_math_yaw_deg(heading_deg: float) -> float:
    """
    Convert compass heading (clockwise from North, 0°=+Y, 90°=+X)
    to mathematical yaw (CCW from +X) used by rot_z.

    In ENU (X=East, Y=North, Z=Up):
        yaw_math_deg = 90° - heading_deg
    """
    return 90.0 - float(heading_deg) % 360.0


def ypr_to_matrix_deg(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """
    Build a 3x3 rotation matrix from yaw/pitch/roll in degrees using:

        R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

    IMPORTANT:
    This function expects yaw_deg to be a *mathematical yaw* angle
    (0° = +X, CCW positive). If your yaw is a compass heading, convert first
    using compass_heading_to_math_yaw_deg(...), or call apply_yaw_pitch_roll_deg
    with yaw_convention="compass" (default).
    """
    yaw = np.deg2rad(float(yaw_deg))
    pitch = np.deg2rad(float(pitch_deg))
    roll = np.deg2rad(float(roll_deg))
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def apply_rigid_transform(
    pc: PointCloud,
    *,
    R: np.ndarray,
    scanner_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    record_history: bool = True,
    label: str = "rigid_transform",
    params: Optional[dict] = None
) -> tuple[PointCloud, np.ndarray]:
    """
    Apply a rigid transform to pc.points:

        p_out = (R @ p_in) + scanner_xyz

    where scanner_xyz is the external/global position of the scanner origin.

    Implementation uses row-vector form:

        p_out = p_in @ R.T + scanner_xyz
    """
    if pc.points.ndim != 2 or pc.points.shape[1] != 3:
        raise ValueError("PointCloud.points must be shape (N,3)")

    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError("R must be a 3x3 matrix")

    scanner_xyz = np.asarray(scanner_xyz, dtype=np.float64).reshape(3,)

    RtR = R.T @ R
    if not np.allclose(RtR, np.eye(3), atol=1e-6):
        raise ValueError("R does not appear orthonormal (R.T @ R != I within tolerance)")

    pts_in = pc.points.astype(np.float64, copy=False)
    pts_out = (pts_in @ R.T) + scanner_xyz
    pts_out = pts_out.astype(np.float32, copy=False)

    new_meta = dict(pc.meta)
    if record_history:
        rec = {
            "stage": label,
            "utc": datetime.now(timezone.utc).isoformat(),
            "params": {
                **(params or {}),
                "scanner_xyz": [float(scanner_xyz[0]), float(scanner_xyz[1]), float(scanner_xyz[2])],
            },
            "n_in": int(pc.points.shape[0]),
            "n_out": int(pc.points.shape[0]),
        }
        new_meta = _append_history(new_meta, rec)

    pc_out = PointCloud(
        points=pts_out,
        reflectivity=pc.reflectivity,
        timestamp=pc.timestamp,
        tag=pc.tag,
        attrs=dict(pc.attrs),
        meta=new_meta
    )
    return pc_out, R


def apply_yaw_pitch_roll_deg(
    pc: PointCloud,
    *,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    scanner_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    record_history: bool = True,
    yaw_input_convention: str = "compass_360",
    yaw_convention: str = "compass",
) -> tuple[PointCloud, np.ndarray]:
    """
    Apply yaw/pitch/roll (degrees) plus translation to a PointCloud.

    Rotation convention:
        R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

    Yaw convention:
        - yaw_convention="compass" (default):
            yaw_deg is a compass heading (clockwise from North; 0°=North, 90°=East)
        - yaw_convention="math":
            yaw_deg is a mathematical yaw (CCW from +X; 0°=+X)

    Transform:
        p_out = (R @ p_in) + scanner_xyz
    """
    yaw_in = float(yaw_deg)
    conv = str(yaw_convention).strip().lower()

    if conv in {"compass", "heading", "compass_heading"}:
        # Existing path: yaw_deg is a compass heading; normalize variant conventions first.
        heading = normalize_compass_heading_deg(yaw_in, yaw_input_convention)
        yaw_used = compass_heading_to_math_yaw_deg(heading)
    elif conv in {"math", "standard", "rz"}:
        yaw_used = yaw_in
    else:
        raise ValueError(f"Unknown yaw_convention={yaw_convention!r}. Use 'compass' or 'math'.")

    R = ypr_to_matrix_deg(yaw_deg=yaw_used, pitch_deg=pitch_deg, roll_deg=roll_deg)

    params = {
        "yaw_input_deg": yaw_in,
        "yaw_used_deg": float(yaw_used),
        "yaw_input_convention": str(yaw_input_convention).strip().lower(),
        "yaw_convention": conv,
        "pitch_deg": float(pitch_deg),
        "roll_deg": float(roll_deg),
        "rotation_order": "Rz(yaw) @ Ry(pitch) @ Rx(roll)",
    }

    return apply_rigid_transform(
        pc,
        R=R,
        scanner_xyz=scanner_xyz,
        record_history=record_history,
        label="apply_yaw_pitch_roll_deg",
        params=params
    )


def z_rotation_deg(angle_deg: float) -> np.ndarray:
    """
    Rotation about +Z by angle_deg using mathematical convention:
      positive is CCW looking from +Z.

    Note: this is not a compass heading; it is a pure mathematical rotation angle.
    """
    return rot_z(np.deg2rad(float(angle_deg)))


def compose_rotations(*Rs: np.ndarray) -> np.ndarray:
    """
    Compose rotations in left-to-right application order.

    compose_rotations(Ra, Rb, Rc) returns Ra @ Rb @ Rc
    """
    R = np.eye(3, dtype=np.float64)
    for Ri in Rs:
        Ri = np.asarray(Ri, dtype=np.float64)
        if Ri.shape != (3, 3):
            raise ValueError("All rotations must be 3x3 matrices")
        R = R @ Ri
    return R
