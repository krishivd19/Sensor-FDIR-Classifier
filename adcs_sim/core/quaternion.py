"""Hamilton quaternion primitives following docs/conventions.md.

Conventions:
- Scalar-first [w, x, y, z] unit quaternions.
- Attitude quaternion q represents Inertial -> Body coordinate transformation.
- Pure functions operating on NumPy float64 arrays; no hidden state.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

_NORM_TOL: float = 1e-12
_GIMBAL_TOL: float = 1e-12


def _as_quat(q: ArrayLike) -> FloatArray:
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(f"Expected quaternion of shape (4,), got {arr.shape}.")
    return arr


def _as_vec3(v: ArrayLike) -> FloatArray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"Expected 3-vector of shape (3,), got {arr.shape}.")
    return arr


def skew_symmetric(v: ArrayLike) -> FloatArray:
    """Return the 3x3 skew-symmetric matrix [v]_x such that [v]_x u = v x u."""
    vec = _as_vec3(v)
    return np.array(
        [
            [0.0, -vec[2], vec[1]],
            [vec[2], 0.0, -vec[0]],
            [-vec[1], vec[0], 0.0],
        ],
        dtype=np.float64,
    )


def quat_conjugate(q: ArrayLike) -> FloatArray:
    """Return the quaternion conjugate q* = [w, -x, -y, -z]."""
    arr = _as_quat(q)
    return np.array([arr[0], -arr[1], -arr[2], -arr[3]], dtype=np.float64)


def quat_normalize(q: ArrayLike) -> FloatArray:
    """Normalize a quaternion to unit norm while preserving its sign hemisphere."""
    arr = _as_quat(q)
    norm = float(np.linalg.norm(arr))
    if norm <= _NORM_TOL:
        raise ValueError(f"Cannot normalize near-zero quaternion (norm={norm:.3e}).")
    return arr / norm


def quat_canonicalize(q: ArrayLike) -> FloatArray:
    """Normalize a quaternion and enforce scalar part w >= 0."""
    unit = quat_normalize(q)
    if unit[0] < 0.0:
        return -unit
    return unit


def quat_multiply(p: ArrayLike, q: ArrayLike) -> FloatArray:
    """Compute Hamilton product p (x) q for scalar-first quaternions."""
    pa = _as_quat(p)
    qa = _as_quat(q)
    pw, px, py, pz = float(pa[0]), float(pa[1]), float(pa[2]), float(pa[3])
    qw, qx, qy, qz = float(qa[0]), float(qa[1]), float(qa[2]), float(qa[3])
    return np.array(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        dtype=np.float64,
    )


def quat_rotate_vec(q: ArrayLike, v_inertial: ArrayLike) -> FloatArray:
    """Transform a 3-vector from Inertial to Body frame: [0, v_B] = q* (x) [0, v_I] (x) q."""
    unit = quat_normalize(q)
    vec = _as_vec3(v_inertial)
    w, x, y, z = float(unit[0]), float(unit[1]), float(unit[2]), float(unit[3])
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    # q* (x) [0, v] (x) q = v + 2*q_v x (q_v x v - w*v)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.array(
        [
            vx - w * tx + (y * tz - z * ty),
            vy - w * ty + (z * tx - x * tz),
            vz - w * tz + (x * ty - y * tx),
        ],
        dtype=np.float64,
    )


def quat_rotate_vec_inv(q: ArrayLike, v_body: ArrayLike) -> FloatArray:
    """Transform a 3-vector from Body to Inertial frame: [0, v_I] = q (x) [0, v_B] (x) q*."""
    unit = quat_normalize(q)
    vec = _as_vec3(v_body)
    w, x, y, z = float(unit[0]), float(unit[1]), float(unit[2]), float(unit[3])
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.array(
        [
            vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx),
        ],
        dtype=np.float64,
    )


def quat_to_dcm(q: ArrayLike) -> FloatArray:
    """Convert unit quaternion (Inertial -> Body) to 3x3 DCM C_BI such that v_B = C_BI v_I."""
    unit = quat_normalize(q)
    w = float(unit[0])
    v = unit[1:]
    vv_t = np.outer(v, v)
    v_norm_sq = float(np.dot(v, v))
    return (
        (w * w - v_norm_sq) * np.eye(3, dtype=np.float64)
        + 2.0 * vv_t
        - 2.0 * w * skew_symmetric(v)
    )


def dcm_to_quat(dcm: ArrayLike) -> FloatArray:
    """Convert 3x3 DCM C_BI (Inertial -> Body) to canonical unit quaternion via Shepperd."""
    c = np.asarray(dcm, dtype=np.float64)
    if c.shape != (3, 3):
        raise ValueError(f"Expected DCM of shape (3, 3), got {c.shape}.")

    trace = float(np.trace(c))
    # Select the largest diagonal branch for numerical stability
    branches = (trace, float(c[0, 0]), float(c[1, 1]), float(c[2, 2]))
    idx = int(np.argmax(branches))

    if idx == 0:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + trace))
        w = 0.25 * s
        x = (c[1, 2] - c[2, 1]) / s
        y = (c[2, 0] - c[0, 2]) / s
        z = (c[0, 1] - c[1, 0]) / s
    elif idx == 1:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + c[0, 0] - c[1, 1] - c[2, 2]))
        w = (c[1, 2] - c[2, 1]) / s
        x = 0.25 * s
        y = (c[0, 1] + c[1, 0]) / s
        z = (c[2, 0] + c[0, 2]) / s
    elif idx == 2:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + c[1, 1] - c[0, 0] - c[2, 2]))
        w = (c[2, 0] - c[0, 2]) / s
        x = (c[0, 1] + c[1, 0]) / s
        y = 0.25 * s
        z = (c[1, 2] + c[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + c[2, 2] - c[0, 0] - c[1, 1]))
        w = (c[0, 1] - c[1, 0]) / s
        x = (c[2, 0] + c[0, 2]) / s
        y = (c[1, 2] + c[2, 1]) / s
        z = 0.25 * s

    return quat_canonicalize(np.array([w, x, y, z], dtype=np.float64))


def axis_angle_to_quat(axis: ArrayLike, angle_rad: float) -> FloatArray:
    """Build unit quaternion from rotation axis and angle (radians)."""
    vec = _as_vec3(axis)
    norm = float(np.linalg.norm(vec))
    if norm <= _NORM_TOL:
        raise ValueError("Rotation axis must have non-zero norm.")
    unit_axis = vec / norm
    half = 0.5 * float(angle_rad)
    sin_half = math.sin(half)
    return quat_normalize(
        np.array(
            [
                math.cos(half),
                unit_axis[0] * sin_half,
                unit_axis[1] * sin_half,
                unit_axis[2] * sin_half,
            ],
            dtype=np.float64,
        )
    )


def quat_to_axis_angle(q: ArrayLike) -> tuple[FloatArray, float]:
    """Convert unit quaternion to shortest-path (unit_axis, angle_rad in [0, pi])."""
    unit = quat_canonicalize(q)
    v = unit[1:]
    v_norm = float(np.linalg.norm(v))
    angle_rad = 2.0 * math.atan2(v_norm, float(unit[0]))
    if v_norm <= _NORM_TOL:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0
    return (v / v_norm), angle_rad


def euler_zyx_to_quat(yaw_rad: float, pitch_rad: float, roll_rad: float) -> FloatArray:
    """Convert intrinsic ZYX (yaw, pitch, roll) Euler angles (rad) to unit quaternion q_BI."""
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ey = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    qz = axis_angle_to_quat(ez, yaw_rad)
    qy = axis_angle_to_quat(ey, pitch_rad)
    qx = axis_angle_to_quat(ex, roll_rad)
    return quat_normalize(quat_multiply(quat_multiply(qz, qy), qx))


def quat_to_euler_zyx(q: ArrayLike) -> tuple[float, float, float]:
    """Convert unit quaternion q_BI to intrinsic ZYX Euler angles (yaw_rad, pitch_rad, roll_rad)."""
    c = quat_to_dcm(q)
    sin_pitch = max(-1.0, min(1.0, -float(c[0, 2])))
    pitch_rad = math.asin(sin_pitch)
    cos_pitch = math.cos(pitch_rad)

    if abs(cos_pitch) > _GIMBAL_TOL:
        yaw_rad = math.atan2(float(c[0, 1]), float(c[0, 0]))
        roll_rad = math.atan2(float(c[1, 2]), float(c[2, 2]))
    else:
        # Gimbal lock: set roll = 0 and fold angle into yaw
        roll_rad = 0.0
        yaw_rad = math.atan2(-float(c[1, 0]), float(c[1, 1]))
    return yaw_rad, pitch_rad, roll_rad


def quat_error(q: ArrayLike, q_ref: ArrayLike) -> FloatArray:
    """Compute shortest-path error quaternion q_e = q_ref* (x) q with q_e[0] >= 0."""
    q_unit = quat_normalize(q)
    q_ref_unit = quat_normalize(q_ref)
    q_e = quat_multiply(quat_conjugate(q_ref_unit), q_unit)
    return quat_canonicalize(q_e)


def quat_kinematics_rhs(q: ArrayLike, omega_rad_s: ArrayLike) -> FloatArray:
    """Compute attitude quaternion derivative q_dot = 0.5 * q (x) [0, omega_B]."""
    qa = _as_quat(q)
    omega = _as_vec3(omega_rad_s)
    pure_omega = np.array([0.0, omega[0], omega[1], omega[2]], dtype=np.float64)
    return 0.5 * quat_multiply(qa, pure_omega)
