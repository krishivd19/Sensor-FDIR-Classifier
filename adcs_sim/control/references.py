"""Attitude reference generators: Sun-pointing, LVLH Nadir-pointing, and arbitrary slew."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.core.frames import lvlh_angular_velocity_lvlh, lvlh_dcm_from_rv
from adcs_sim.core.quaternion import (
    axis_angle_to_quat,
    dcm_to_quat,
    quat_canonicalize,
    quat_multiply,
    quat_normalize,
    quat_rotate_vec,
)

FloatArray = NDArray[np.float64]

_NORM_TOL: float = 1e-12


@dataclass(frozen=True)
class PointingReference:
    """Target attitude and angular-rate feedforward for pointing controllers."""

    q_ref: FloatArray  # [w, x, y, z] Inertial -> Reference Body
    omega_ref_rad_s: FloatArray  # Reference angular velocity expressed in Reference frame (rad/s)
    omega_dot_ref_rad_s2: FloatArray  # Reference angular acceleration in Reference frame (rad/s^2)


def _unit_vec(v: ArrayLike) -> FloatArray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n <= _NORM_TOL:
        raise ValueError("Direction vector must be non-zero.")
    return arr / n


def _quat_aligning_a_to_b(vec_a: FloatArray, vec_b: FloatArray) -> FloatArray:
    """Return unit quaternion q_AB such that C_BI(q_AB) @ vec_a == vec_b (passive transform)."""
    a = _unit_vec(vec_a)
    b = _unit_vec(vec_b)
    dot = max(-1.0, min(1.0, float(np.dot(a, b))))
    if dot > 1.0 - _NORM_TOL:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -1.0 + _NORM_TOL:
        ref = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(a[0])) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        axis = np.cross(a, ref)
        axis /= float(np.linalg.norm(axis))
        return axis_angle_to_quat(axis, math.pi)

    # Passive rotation rotating vector a -> b is -theta about (a x b)/|a x b|
    cross = np.cross(a, b)
    angle = math.acos(dot)
    return axis_angle_to_quat(-cross, angle)


def sun_pointing_reference(
    sun_eci_unit: ArrayLike,
    sun_axis_body: ArrayLike,
    *,
    q_est_current: ArrayLike | None = None,
) -> PointingReference:
    """Generate Sun-pointing reference aligning sun_axis_body to sun_eci_unit.

    When q_est_current is provided, chooses the minimum-angle rotation from current
    attitude (free roll about the sun line).
    """
    s_eci = _unit_vec(sun_eci_unit)
    u_body = _unit_vec(sun_axis_body)

    if q_est_current is None:
        q_ref = _quat_aligning_a_to_b(s_eci, u_body)
    else:
        q_cur = quat_normalize(q_est_current)
        s_body_cur = quat_rotate_vec(q_cur, s_eci)
        dq_align = _quat_aligning_a_to_b(s_body_cur, u_body)
        q_ref = quat_canonicalize(quat_multiply(q_cur, dq_align))

    return PointingReference(
        q_ref=q_ref,
        omega_ref_rad_s=np.zeros(3, dtype=np.float64),
        omega_dot_ref_rad_s2=np.zeros(3, dtype=np.float64),
    )


def nadir_pointing_reference(
    r_eci_m: ArrayLike,
    v_eci_m_s: ArrayLike,
    nadir_axis_body: ArrayLike = (0.0, 0.0, 1.0),
    ram_axis_body: ArrayLike = (1.0, 0.0, 0.0),
) -> PointingReference:
    """Generate LVLH Nadir-pointing reference with orbit-rate feedforward."""
    z_b = _unit_vec(nadir_axis_body)
    x_b = _unit_vec(ram_axis_body)
    y_b = np.cross(z_b, x_b)
    y_b /= float(np.linalg.norm(y_b))

    c_b_lvlh = np.column_stack((x_b, y_b, z_b)).astype(np.float64)
    c_lvlh_eci = lvlh_dcm_from_rv(r_eci_m, v_eci_m_s)
    c_ref_eci = np.asarray(c_b_lvlh @ c_lvlh_eci, dtype=np.float64)
    q_ref = dcm_to_quat(c_ref_eci)

    omega_lvlh = lvlh_angular_velocity_lvlh(r_eci_m, v_eci_m_s)
    omega_ref = np.asarray(c_b_lvlh @ omega_lvlh, dtype=np.float64)
    return PointingReference(
        q_ref=q_ref,
        omega_ref_rad_s=omega_ref,
        omega_dot_ref_rad_s2=np.zeros(3, dtype=np.float64),
    )


def quaternion_slew_reference(
    q_target_bi: ArrayLike,
    omega_ref_rad_s: ArrayLike | None = None,
) -> PointingReference:
    """Generate an arbitrary fixed or constant-rate quaternion slew reference."""
    w_ref = (
        np.zeros(3, dtype=np.float64)
        if omega_ref_rad_s is None
        else np.asarray(omega_ref_rad_s, dtype=np.float64).copy()
    )
    return PointingReference(
        q_ref=quat_canonicalize(q_target_bi),
        omega_ref_rad_s=w_ref,
        omega_dot_ref_rad_s2=np.zeros(3, dtype=np.float64),
    )
