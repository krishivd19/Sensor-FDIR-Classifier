"""Quaternion-error PD pointing controller with inertia-scaled gains and anti-windup.

Rule 2 compliance: step_pd_pointing accepts ONLY Estimate, never TruthState.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.config.schema import PointingControlConfig
from adcs_sim.control.references import PointingReference
from adcs_sim.core.quaternion import quat_error, quat_rotate_vec
from adcs_sim.core.types import Estimate

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PointingState:
    """Internal integrator / anti-windup state for pointing controllers."""

    int_err_rad_s: FloatArray


@dataclass(frozen=True)
class PointingOutput:
    """Body-frame control torque command and tracking error diagnostics."""

    tau_bus_cmd_Nm: FloatArray
    q_err: FloatArray
    omega_err_rad_s: FloatArray


def init_pointing_state() -> PointingState:
    """Initialize pointing controller state."""
    return PointingState(int_err_rad_s=np.zeros(3, dtype=np.float64))


def compute_pd_gains(
    inertia_kgm2: ArrayLike,
    wn_rad_s: float,
    zeta: float,
) -> tuple[FloatArray, FloatArray]:
    """Compute matrix PD gains Kp = 2*wn^2*J and Kd = 2*zeta*wn*J."""
    j = np.asarray(inertia_kgm2, dtype=np.float64)
    sym_j = 0.5 * (j + j.T)
    kp = 2.0 * (wn_rad_s**2) * sym_j
    kd = 2.0 * zeta * wn_rad_s * sym_j
    return np.asarray(kp, dtype=np.float64), np.asarray(kd, dtype=np.float64)


def compute_feedforward_torque_nm(
    estimate: Estimate,
    q_err: ArrayLike,
    omega_err_rad_s: ArrayLike,
    reference: PointingReference,
    inertia_kgm2: ArrayLike,
) -> FloatArray:
    """Compute gyroscopic + reference-rate feedforward torque from Estimate only."""
    j = np.asarray(inertia_kgm2, dtype=np.float64)
    w_hat = estimate.omega_hat_rad_s
    h_w = (
        np.zeros(3, dtype=np.float64)
        if estimate.h_wheel_meas_Nms is None
        else estimate.h_wheel_meas_Nms
    )
    tau_gyro = np.cross(w_hat, j @ w_hat + h_w)

    # Rotate reference rates from Reference frame to Body frame using q_err (R -> B)
    w_err = np.asarray(omega_err_rad_s, dtype=np.float64)
    w_ref_b = quat_rotate_vec(q_err, reference.omega_ref_rad_s)
    w_dot_ref_b = quat_rotate_vec(q_err, reference.omega_dot_ref_rad_s2)
    tau_ref = j @ (-np.cross(w_err, w_ref_b) + w_dot_ref_b)
    return np.asarray(tau_gyro + tau_ref, dtype=np.float64)


def step_pd_pointing(
    estimate: Estimate,
    reference: PointingReference,
    state: PointingState,
    cfg: PointingControlConfig,
    inertia_kgm2: ArrayLike,
    dt_s: float,
    *,
    last_tau_achieved_Nm: ArrayLike | None = None,
    last_tau_cmd_Nm: ArrayLike | None = None,
    ki_rad_s2: float = 0.0,
) -> tuple[PointingOutput, PointingState]:
    """Compute PD pointing bus torque command from Estimate and PointingReference only."""
    q_err = quat_error(estimate.q_hat, reference.q_ref)
    w_ref_b = quat_rotate_vec(q_err, reference.omega_ref_rad_s)
    omega_err = estimate.omega_hat_rad_s - w_ref_b

    kp, kd = compute_pd_gains(inertia_kgm2, cfg.wn_rad_s, cfg.zeta)
    q_vec = q_err[1:].copy()
    if cfg.max_slew_rate_deg_s is not None and cfg.wn_rad_s > 0.0:
        max_rate_rad_s = math.radians(cfg.max_slew_rate_deg_s)
        max_q_vec = max_rate_rad_s * cfg.zeta / cfg.wn_rad_s
        q_vec_norm = float(np.linalg.norm(q_vec))
        if q_vec_norm > max_q_vec:
            q_vec = q_vec * (max_q_vec / q_vec_norm)
    tau_fb = -(kp @ q_vec) - (kd @ omega_err)

    int_err = state.int_err_rad_s.copy()
    if ki_rad_s2 > 0.0:
        aw_term = np.zeros(3, dtype=np.float64)
        if last_tau_achieved_Nm is not None and last_tau_cmd_Nm is not None:
            aw_term = cfg.anti_windup_gain * (
                np.asarray(last_tau_achieved_Nm, dtype=np.float64)
                - np.asarray(last_tau_cmd_Nm, dtype=np.float64)
            )
        int_err = int_err + (2.0 * q_err[1:] + aw_term) * dt_s
        tau_fb = tau_fb - (ki_rad_s2 * np.asarray(inertia_kgm2, dtype=np.float64)) @ int_err

    if cfg.use_gyroscopic_ff:
        tau_ff = compute_feedforward_torque_nm(estimate, q_err, omega_err, reference, inertia_kgm2)
    else:
        tau_ff = np.zeros(3, dtype=np.float64)

    tau_cmd = np.asarray(tau_fb + tau_ff, dtype=np.float64)
    out = PointingOutput(tau_bus_cmd_Nm=tau_cmd, q_err=q_err, omega_err_rad_s=omega_err)
    return out, PointingState(int_err_rad_s=int_err)
