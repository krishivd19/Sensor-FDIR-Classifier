"""LQR attitude pointing controller via CARE linearization and unified PD/LQR dispatcher.

Rule 2 compliance: step_lqr_pointing and step_pointing accept ONLY Estimate, never TruthState.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_continuous_are

from adcs_sim.config.schema import PointingControlConfig
from adcs_sim.control.pd_pointing import (
    PointingOutput,
    PointingState,
    compute_feedforward_torque_nm,
    step_pd_pointing,
)
from adcs_sim.control.references import PointingReference
from adcs_sim.core.quaternion import quat_error, quat_rotate_vec
from adcs_sim.core.types import Estimate

FloatArray = NDArray[np.float64]


def compute_lqr_gain(
    inertia_kgm2: ArrayLike,
    cfg: PointingControlConfig,
) -> FloatArray:
    """Solve continuous algebraic Riccati equation (CARE) for 3x6 LQR feedback gain K."""
    j = np.asarray(inertia_kgm2, dtype=np.float64)
    sym_j = 0.5 * (j + j.T)
    j_inv = np.linalg.inv(sym_j)

    a_mat = np.zeros((6, 6), dtype=np.float64)
    a_mat[:3, 3:] = np.eye(3, dtype=np.float64)

    b_mat = np.zeros((6, 3), dtype=np.float64)
    b_mat[3:, :] = j_inv

    q_mat = np.diag([cfg.lqr_q_att] * 3 + [cfg.lqr_q_rate] * 3).astype(np.float64)
    r_mat = cfg.lqr_r_torque * np.eye(3, dtype=np.float64)

    p_are = solve_continuous_are(a_mat, b_mat, q_mat, r_mat)
    r_inv = np.linalg.inv(r_mat)
    return np.asarray(r_inv @ b_mat.T @ p_are, dtype=np.float64)


def step_lqr_pointing(
    estimate: Estimate,
    reference: PointingReference,
    state: PointingState,
    cfg: PointingControlConfig,
    inertia_kgm2: ArrayLike,
    *,
    k_lqr: FloatArray | None = None,
) -> tuple[PointingOutput, PointingState]:
    """Compute LQR pointing bus torque command from Estimate and PointingReference only."""
    q_err = quat_error(estimate.q_hat, reference.q_ref)
    w_ref_b = quat_rotate_vec(q_err, reference.omega_ref_rad_s)
    omega_err = estimate.omega_hat_rad_s - w_ref_b

    gain = compute_lqr_gain(inertia_kgm2, cfg) if k_lqr is None else k_lqr
    q_vec = q_err[1:].copy()
    if cfg.max_slew_rate_deg_s is not None:
        max_rate_rad_s = math.radians(cfg.max_slew_rate_deg_s)
        # Approximate cascade slew cap via Frobenius ratio of position vs rate gain
        k_att_norm = float(np.linalg.norm(gain[:, :3]))
        k_rate_norm = max(1e-12, float(np.linalg.norm(gain[:, 3:])))
        max_theta = max_rate_rad_s * k_rate_norm / k_att_norm
        theta_vec = 2.0 * q_vec
        th_norm = float(np.linalg.norm(theta_vec))
        if th_norm > max_theta:
            q_vec = q_vec * (max_theta / th_norm)
    x_err = np.concatenate([2.0 * q_vec, omega_err]).astype(np.float64)
    tau_fb = -(gain @ x_err)

    if cfg.use_gyroscopic_ff:
        tau_ff = compute_feedforward_torque_nm(estimate, q_err, omega_err, reference, inertia_kgm2)
    else:
        tau_ff = np.zeros(3, dtype=np.float64)

    tau_cmd = np.asarray(tau_fb + tau_ff, dtype=np.float64)
    out = PointingOutput(tau_bus_cmd_Nm=tau_cmd, q_err=q_err, omega_err_rad_s=omega_err)
    return out, state


def step_pointing(
    estimate: Estimate,
    reference: PointingReference,
    state: PointingState,
    cfg: PointingControlConfig,
    inertia_kgm2: ArrayLike,
    dt_s: float,
    *,
    k_lqr: FloatArray | None = None,
    last_tau_achieved_Nm: ArrayLike | None = None,
    last_tau_cmd_Nm: ArrayLike | None = None,
) -> tuple[PointingOutput, PointingState]:
    """Unified pointing controller interface switching on cfg.mode ('pd' | 'lqr')."""
    if cfg.mode == "pd":
        return step_pd_pointing(
            estimate,
            reference,
            state,
            cfg,
            inertia_kgm2,
            dt_s,
            last_tau_achieved_Nm=last_tau_achieved_Nm,
            last_tau_cmd_Nm=last_tau_cmd_Nm,
        )
    if cfg.mode == "lqr":
        return step_lqr_pointing(estimate, reference, state, cfg, inertia_kgm2, k_lqr=k_lqr)
    raise ValueError(f"Unsupported pointing control mode '{cfg.mode}'.")
