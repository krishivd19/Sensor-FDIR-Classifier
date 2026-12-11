"""6-state Multiplicative Extended Kalman Filter (MEKF) for CubeSat attitude & gyro bias.

State correction: dx = [delta_theta(3), delta_bias(3)]^T in Body frame.
Truth/Estimate separation: consumes only sensor readings & inertial reference models,
outputs Estimate dataclass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import chi2

from adcs_sim.config.schema import EstimationConfig, GyroConfig, MagnetometerConfig, SunSensorConfig
from adcs_sim.core.quaternion import (
    axis_angle_to_quat,
    quat_multiply,
    quat_normalize,
    quat_rotate_vec,
    skew_symmetric,
)
from adcs_sim.core.types import Estimate
from adcs_sim.sensors.gyro import gyro_noise_sigmas_si

FloatArray = NDArray[np.float64]

_DEG_TO_RAD: float = math.pi / 180.0
_SEC_PER_HOUR: float = 3600.0
_UT_TO_T: float = 1.0e-6
_NORM_TOL: float = 1e-12


@dataclass(frozen=True)
class MekfUpdateLog:
    """Per-update MEKF innovation, covariance, NIS, and attitude correction log."""

    sensor_id: Literal["mag", "sun"]
    innov: FloatArray  # 3-vector innovation (T for mag; rad in body tangent plane for sun)
    s_mat: FloatArray  # 3x3 SPD innovation covariance
    norm_innov: FloatArray  # 3-vector S^{-1/2} @ innov
    nis: float
    dof: int
    accepted: bool
    att_corr_rad: float


@dataclass(frozen=True)
class MekfState:
    """Internal filter state for 6-state MEKF."""

    t_s: float
    q_hat: FloatArray  # [w, x, y, z] Inertial -> Body
    bias_hat_rad_s: FloatArray  # Gyro bias estimate (rad/s)
    p_cov: FloatArray  # 6x6 error covariance (rad^2, (rad/s)^2)
    omega_hat_rad_s: FloatArray  # Latest bias-corrected angular rate (rad/s)
    valid: bool
    last_mag_nis: float | None = None
    last_sun_nis: float | None = None
    mag_accepted: bool = False
    sun_accepted: bool = False
    last_mag_update: MekfUpdateLog | None = None
    last_sun_update: MekfUpdateLog | None = None


def init_mekf_state(
    est_cfg: EstimationConfig,
    q0_init: ArrayLike | None = None,
    bias0_rad_s: ArrayLike | None = None,
    t0_s: float = 0.0,
) -> MekfState:
    """Initialize 6-state MEKF with diagonal prior covariance."""
    q0 = (
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if q0_init is None
        else quat_normalize(q0_init)
    )
    b0 = (
        np.zeros(3, dtype=np.float64)
        if bias0_rad_s is None
        else np.asarray(bias0_rad_s, dtype=np.float64).copy()
    )
    sigma_att = est_cfg.p0_att_deg * _DEG_TO_RAD
    sigma_bias = est_cfg.p0_bias_deg_h * _DEG_TO_RAD / _SEC_PER_HOUR
    p0 = np.diag(
        [sigma_att**2] * 3 + [sigma_bias**2] * 3
    ).astype(np.float64)
    return MekfState(
        t_s=float(t0_s),
        q_hat=q0,
        bias_hat_rad_s=b0,
        p_cov=p0,
        omega_hat_rad_s=np.zeros(3, dtype=np.float64),
        valid=True,
    )


def mekf_propagate(
    state: MekfState,
    omega_meas_rad_s: ArrayLike,
    dt_s: float,
    gyro_cfg: GyroConfig,
) -> MekfState:
    """Propagate attitude quaternion and 6x6 error covariance using gyro measurement."""
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}.")

    omega_m = np.asarray(omega_meas_rad_s, dtype=np.float64)
    omega_hat = omega_m - state.bias_hat_rad_s
    w_norm = float(np.linalg.norm(omega_hat))
    ang = w_norm * dt_s
    if ang > _NORM_TOL:
        dq = axis_angle_to_quat(omega_hat, ang)
        q_prop = quat_normalize(quat_multiply(state.q_hat, dq))
    else:
        q_prop = state.q_hat.copy()

    # Exact analytical state-transition matrix Phi = exp(F * dt_s)
    i3 = np.eye(3, dtype=np.float64)
    wx = skew_symmetric(omega_hat)
    if ang > 1e-6:
        u_x = wx / w_norm
        u_x2 = u_x @ u_x
        s_th = math.sin(ang)
        c_th = math.cos(ang)
        phi11 = i3 - s_th * u_x + (1.0 - c_th) * u_x2
        phi12 = -dt_s * (
            i3 - ((1.0 - c_th) / ang) * u_x + ((ang - s_th) / ang) * u_x2
        )
    else:
        wx2 = wx @ wx
        phi11 = i3 - dt_s * wx + 0.5 * (dt_s**2) * wx2
        phi12 = -dt_s * i3 + 0.5 * (dt_s**2) * wx - (1.0 / 6.0) * (dt_s**3) * wx2

    phi = np.zeros((6, 6), dtype=np.float64)
    phi[:3, :3] = phi11
    phi[:3, 3:] = phi12
    phi[3:, 3:] = i3

    sigma_v, sigma_u, _ = gyro_noise_sigmas_si(gyro_cfg)
    qd = np.zeros((6, 6), dtype=np.float64)
    qd[:3, :3] = (sigma_v**2 * dt_s + (1.0 / 3.0) * (sigma_u**2) * (dt_s**3)) * np.eye(
        3, dtype=np.float64
    )
    cross = -0.5 * (sigma_u**2) * (dt_s**2) * np.eye(3, dtype=np.float64)
    qd[:3, 3:] = cross
    qd[3:, :3] = cross
    qd[3:, 3:] = (sigma_u**2 * dt_s) * np.eye(3, dtype=np.float64)

    p_prop = phi @ state.p_cov @ phi.T + qd
    p_prop = 0.5 * (p_prop + p_prop.T)

    return MekfState(
        t_s=state.t_s + dt_s,
        q_hat=q_prop,
        bias_hat_rad_s=state.bias_hat_rad_s.copy(),
        p_cov=p_prop,
        omega_hat_rad_s=omega_hat,
        valid=state.valid,
    )


def _tangent_basis(unit_vec: FloatArray) -> FloatArray:
    """Return 2x3 orthonormal basis U spanning the plane perpendicular to unit_vec."""
    ux, uy, uz = float(unit_vec[0]), float(unit_vec[1]), float(unit_vec[2])
    rx, ry, rz = (1.0, 0.0, 0.0) if abs(ux) < 0.9 else (0.0, 1.0, 0.0)
    u1x, u1y, u1z = uy * rz - uz * ry, uz * rx - ux * rz, ux * ry - uy * rx
    n1 = math.sqrt(u1x * u1x + u1y * u1y + u1z * u1z)
    u1x, u1y, u1z = u1x / n1, u1y / n1, u1z / n1
    u2x, u2y, u2z = uy * u1z - uz * u1y, uz * u1x - ux * u1z, ux * u1y - uy * u1x
    return np.array([[u1x, u1y, u1z], [u2x, u2y, u2z]], dtype=np.float64)


@lru_cache(maxsize=16)
def _chi2_gate(prob: float, dof: int) -> float:
    return float(chi2.ppf(prob, df=dof))


def _whiten_innov(s_mat: FloatArray, innov: FloatArray) -> FloatArray:
    """Compute symmetric S^{-1/2} @ innov so ||norm_innov||^2 == innov^T S^{-1} innov."""
    s_sym = 0.5 * (s_mat + s_mat.T)
    eigvals, eigvecs = np.linalg.eigh(s_sym)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 1e-30))
    return np.asarray(eigvecs @ (inv_sqrt * (eigvecs.T @ innov)), dtype=np.float64)


def _kalman_update_joseph(
    q_hat: FloatArray,
    bias_hat: FloatArray,
    p_cov: FloatArray,
    innov: FloatArray,
    h_mat: FloatArray,
    r_mat: FloatArray,
    nis_gate_prob: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float, bool, float]:
    """Perform chi-square gated Joseph-form MEKF measurement update and reset."""
    s_mat = h_mat @ p_cov @ h_mat.T + r_mat
    s_mat = 0.5 * (s_mat + s_mat.T)
    s_inv_nu = np.linalg.solve(s_mat, innov)
    nis = float(innov @ s_inv_nu)

    dof = innov.size
    gate = _chi2_gate(nis_gate_prob, dof)
    if nis > gate:
        return q_hat, bias_hat, p_cov, s_mat, nis, False, 0.0

    k_gain = np.linalg.solve(s_mat.T, (p_cov @ h_mat.T).T).T
    dx = k_gain @ innov
    d_theta = dx[:3]
    d_bias = dx[3:]

    i6 = np.eye(6, dtype=np.float64)
    i_kh = i6 - k_gain @ h_mat
    p_upd = i_kh @ p_cov @ i_kh.T + k_gain @ r_mat @ k_gain.T
    p_upd = 0.5 * (p_upd + p_upd.T)

    # Multiplicative reset on quaternion and additive reset on bias
    theta_norm = float(np.linalg.norm(d_theta))
    if theta_norm > _NORM_TOL:
        dq = axis_angle_to_quat(d_theta, theta_norm)
        q_upd = quat_normalize(quat_multiply(q_hat, dq))
    else:
        dq_lin = np.array([1.0, 0.5 * d_theta[0], 0.5 * d_theta[1], 0.5 * d_theta[2]])
        q_upd = quat_normalize(quat_multiply(q_hat, dq_lin))
    bias_upd = bias_hat + d_bias

    # Covariance reset projection Gamma * P * Gamma^T
    gamma = np.eye(6, dtype=np.float64)
    gamma[:3, :3] = np.eye(3, dtype=np.float64) - 0.5 * skew_symmetric(d_theta)
    p_reset = gamma @ p_upd @ gamma.T
    p_reset = 0.5 * (p_reset + p_reset.T)

    return q_upd, bias_upd, p_reset, s_mat, nis, True, theta_norm


def mekf_update_mag(
    state: MekfState,
    b_meas_body_T: ArrayLike,
    b_ref_eci_T: ArrayLike,
    mag_cfg: MagnetometerConfig,
    est_cfg: EstimationConfig,
) -> MekfState:
    """Sequential 3-DOF vector update from calibrated magnetometer reading."""
    b_meas = np.asarray(b_meas_body_T, dtype=np.float64)
    # Remove known static hard-iron & soft-iron calibration if present
    soft_inv = np.linalg.inv(np.asarray(mag_cfg.soft_iron, dtype=np.float64))
    b_cal = soft_inv @ (b_meas - np.asarray(mag_cfg.bias_uT, dtype=np.float64) * _UT_TO_T)

    b_hat_body = quat_rotate_vec(state.q_hat, b_ref_eci_T)
    innov = b_cal - b_hat_body

    h_mat = np.zeros((3, 6), dtype=np.float64)
    h_mat[:, :3] = skew_symmetric(b_hat_body)

    sigma_b_T = max(mag_cfg.noise_uT, 1e-4) * _UT_TO_T
    r_mat = (sigma_b_T**2) * (soft_inv @ soft_inv.T)

    q_upd, bias_upd, p_upd, s_mat, nis, accepted, att_corr_rad = _kalman_update_joseph(
        state.q_hat,
        state.bias_hat_rad_s,
        state.p_cov,
        innov,
        h_mat,
        r_mat,
        est_cfg.nis_gate_prob,
    )
    mag_log = MekfUpdateLog(
        sensor_id="mag",
        innov=innov.copy(),
        s_mat=s_mat,
        norm_innov=_whiten_innov(s_mat, innov),
        nis=nis,
        dof=3,
        accepted=accepted,
        att_corr_rad=att_corr_rad,
    )
    return MekfState(
        t_s=state.t_s,
        q_hat=q_upd,
        bias_hat_rad_s=bias_upd,
        p_cov=p_upd,
        omega_hat_rad_s=state.omega_hat_rad_s,
        valid=state.valid,
        last_mag_nis=nis,
        last_sun_nis=state.last_sun_nis,
        mag_accepted=accepted,
        sun_accepted=state.sun_accepted,
        last_mag_update=mag_log,
        last_sun_update=state.last_sun_update,
    )


def mekf_update_sun(
    state: MekfState,
    sun_meas_body: ArrayLike,
    sun_ref_eci_unit: ArrayLike,
    sun_cfg: SunSensorConfig,
    est_cfg: EstimationConfig,
    *,
    include_albedo: bool = True,
) -> MekfState:
    """Sequential 2-DOF tangent-plane update from unit Sun sensor vector."""
    s_meas = np.asarray(sun_meas_body, dtype=np.float64)
    s_norm = float(np.linalg.norm(s_meas))
    if s_norm <= _NORM_TOL:
        return state
    s_meas_u = s_meas / s_norm

    s_hat_body = quat_rotate_vec(state.q_hat, sun_ref_eci_unit)
    u_basis = _tangent_basis(s_hat_body)

    innov_2d = u_basis @ (s_meas_u - s_hat_body)
    h_full = np.zeros((3, 6), dtype=np.float64)
    h_full[:, :3] = skew_symmetric(s_hat_body)
    h_2d = u_basis @ h_full

    sigma_noise = sun_cfg.noise_deg * _DEG_TO_RAD
    sigma_alb = sun_cfg.albedo_err_deg * _DEG_TO_RAD if include_albedo else 0.0
    sigma_rad = max(math.hypot(sigma_noise, sigma_alb), 1e-5)
    r_2d = (sigma_rad**2) * np.eye(2, dtype=np.float64)

    q_upd, bias_upd, p_upd, s_2d, nis, accepted, att_corr_rad = _kalman_update_joseph(
        state.q_hat,
        state.bias_hat_rad_s,
        state.p_cov,
        innov_2d,
        h_2d,
        r_2d,
        est_cfg.nis_gate_prob,
    )
    # Embed 2D tangent-plane innovation & covariance into 3D body frame (radial variance = 1.0)
    innov_3d = np.asarray(u_basis.T @ innov_2d, dtype=np.float64)
    s_embed = u_basis.T @ s_2d @ u_basis + np.outer(s_hat_body, s_hat_body)
    s_3d = 0.5 * (s_embed + s_embed.T)
    sun_log = MekfUpdateLog(
        sensor_id="sun",
        innov=innov_3d,
        s_mat=s_3d,
        norm_innov=_whiten_innov(s_3d, innov_3d),
        nis=nis,
        dof=2,
        accepted=accepted,
        att_corr_rad=att_corr_rad,
    )
    return MekfState(
        t_s=state.t_s,
        q_hat=q_upd,
        bias_hat_rad_s=bias_upd,
        p_cov=p_upd,
        omega_hat_rad_s=state.omega_hat_rad_s,
        valid=state.valid,
        last_mag_nis=state.last_mag_nis,
        last_sun_nis=nis,
        mag_accepted=state.mag_accepted,
        sun_accepted=accepted,
        last_mag_update=state.last_mag_update,
        last_sun_update=sun_log,
    )


def mekf_to_estimate(
    state: MekfState,
    *,
    b_meas_body_T: FloatArray | None = None,
    sun_meas_body: FloatArray | None = None,
    sun_valid: bool = False,
    h_wheel_meas_Nms: FloatArray | None = None,
    wheel_saturated: bool = False,
) -> Estimate:
    """Convert internal MEKF state into an Estimate dataclass for FSW consumption."""
    return Estimate(
        t_s=state.t_s,
        q_hat=state.q_hat.copy(),
        omega_hat_rad_s=state.omega_hat_rad_s.copy(),
        bias_hat_rad_s=state.bias_hat_rad_s.copy(),
        p_cov=state.p_cov.copy(),
        valid=state.valid,
        b_meas_body_T=None if b_meas_body_T is None else b_meas_body_T.copy(),
        sun_meas_body=None if sun_meas_body is None else sun_meas_body.copy(),
        sun_valid=sun_valid,
        h_wheel_meas_Nms=None if h_wheel_meas_Nms is None else h_wheel_meas_Nms.copy(),
        wheel_saturated=wheel_saturated,
    )
