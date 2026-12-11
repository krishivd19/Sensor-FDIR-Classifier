"""Reaction-wheel momentum management via magnetorquer cross-product dumping.

Law:
    m_cmd = (k / |B|^2) * (h_err x B),   h_err = h_w - h_ref

Note on controllability:
    Realized torque tau_mtq = m x B satisfies tau_mtq . B = 0, so the momentum
    component parallel to the instantaneous geomagnetic field B is instantaneously
    uncontrollable. Three-axis unloading relies on orbital variation of B in Body/ECI.

Rule 2 compliance: step_momentum_dump accepts ONLY Estimate, never TruthState.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.actuators.magnetorquer import saturate_dipole
from adcs_sim.config.schema import MagnetorquersConfig, MomentumDumpConfig
from adcs_sim.core.types import Estimate

FloatArray = NDArray[np.float64]

_B_MIN_T: float = 1.0e-7


@dataclass(frozen=True)
class MomentumDumpState:
    """Hysteresis and cached B-field state for momentum dumping."""

    dump_active: bool
    last_b_T: FloatArray | None
    m_cmd_hold_Am2: FloatArray


@dataclass(frozen=True)
class MomentumDumpOutput:
    """Momentum dump dipole command and hysteresis status."""

    dipole_cmd_Am2: FloatArray
    dump_active: bool
    momentum_frac: float
    saturated: bool


def init_momentum_dump_state() -> MomentumDumpState:
    """Initialize momentum dump state."""
    return MomentumDumpState(
        dump_active=False,
        last_b_T=None,
        m_cmd_hold_Am2=np.zeros(3, dtype=np.float64),
    )


def step_momentum_dump(
    estimate: Estimate,
    state: MomentumDumpState,
    dump_cfg: MomentumDumpConfig,
    mtq_cfg: MagnetorquersConfig,
    max_momentum_Nms: float,
    *,
    direction_preserving_sat: bool = True,
    h_wheels_meas_Nms: ArrayLike | None = None,
) -> tuple[MomentumDumpOutput, MomentumDumpState]:
    """Update hysteresis trigger and compute magnetorquer dump dipole from Estimate only.

    Handles magnetometer blanking: updates cached B_body only when estimate.b_meas_body_T
    is non-None (quiet sample window) and holds dipole during actuation windows.
    """
    if max_momentum_Nms <= 0.0:
        raise ValueError(f"max_momentum_Nms must be positive, got {max_momentum_Nms}.")

    last_b = state.last_b_T
    if estimate.b_meas_body_T is not None:
        last_b = np.asarray(estimate.b_meas_body_T, dtype=np.float64).copy()

    h_body = (
        np.zeros(3, dtype=np.float64)
        if estimate.h_wheel_meas_Nms is None
        else np.asarray(estimate.h_wheel_meas_Nms, dtype=np.float64)
    )
    h_ref = (
        np.zeros(3, dtype=np.float64)
        if dump_cfg.h_ref_Nms is None
        else np.asarray(dump_cfg.h_ref_Nms, dtype=np.float64)
    )
    h_err = h_body - h_ref

    if h_wheels_meas_Nms is not None:
        hw_arr = np.asarray(h_wheels_meas_Nms, dtype=np.float64)
        mom_frac = float(np.max(np.abs(hw_arr))) / max_momentum_Nms
    else:
        mom_frac = float(np.linalg.norm(h_err)) / max_momentum_Nms

    # Hysteresis state transition
    active = state.dump_active
    if not active and mom_frac >= dump_cfg.on_frac:
        active = True
    elif active and mom_frac <= dump_cfg.off_frac:
        active = False

    if not active or last_b is None:
        zero_m = np.zeros(3, dtype=np.float64)
        new_state = MomentumDumpState(
            dump_active=active,
            last_b_T=last_b,
            m_cmd_hold_Am2=zero_m,
        )
        return (
            MomentumDumpOutput(
                dipole_cmd_Am2=zero_m.copy(),
                dump_active=active,
                momentum_frac=mom_frac,
                saturated=False,
            ),
            new_state,
        )

    b_norm_sq = float(np.dot(last_b, last_b))
    if b_norm_sq <= _B_MIN_T**2:
        m_raw = np.zeros(3, dtype=np.float64)
    else:
        m_raw = (dump_cfg.k_dump_1_s / b_norm_sq) * np.cross(h_err, last_b)

    m_cmd, saturated = saturate_dipole(
        m_raw, mtq_cfg.max_dipole_Am2, direction_preserving=direction_preserving_sat
    )
    new_state = MomentumDumpState(
        dump_active=active,
        last_b_T=last_b,
        m_cmd_hold_Am2=m_cmd,
    )
    return (
        MomentumDumpOutput(
            dipole_cmd_Am2=m_cmd.copy(),
            dump_active=active,
            momentum_frac=mom_frac,
            saturated=saturated,
        ),
        new_state,
    )
