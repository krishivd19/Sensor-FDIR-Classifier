"""B-dot detumble controller with low-pass finite-difference B_dot and blanking support.

Rule 2 compliance: step_bdot accepts ONLY Estimate, never TruthState.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.actuators.magnetorquer import saturate_dipole
from adcs_sim.config.schema import DetumbleControlConfig, MagnetorquersConfig
from adcs_sim.core.types import Estimate

FloatArray = NDArray[np.float64]

_RE_IGRF_M: float = 6371200.0
_B_EQ_REF_T: float = 3.0e-5
_DT_TOL: float = 1e-9


@dataclass(frozen=True)
class BdotState:
    """Internal filter and ZOH state for the B-dot detumble controller."""

    last_b_T: FloatArray | None
    last_b_t_s: float | None
    b_dot_filt_T_s: FloatArray
    m_cmd_hold_Am2: FloatArray


@dataclass(frozen=True)
class BdotOutput:
    """B-dot controller output."""

    dipole_cmd_Am2: FloatArray
    b_dot_filt_T_s: FloatArray
    saturated: bool


def init_bdot_state() -> BdotState:
    """Initialize B-dot controller state."""
    return BdotState(
        last_b_T=None,
        last_b_t_s=None,
        b_dot_filt_T_s=np.zeros(3, dtype=np.float64),
        m_cmd_hold_Am2=np.zeros(3, dtype=np.float64),
    )


def auto_bdot_gain_am2_s_t(
    orbit_period_s: float,
    inc_rad: float,
    inertia_kgm2: ArrayLike,
    semi_major_axis_m: float,
) -> float:
    """Compute Avanzini-Giulietti B-dot gain converted to unnormalized m = -k * B_dot units.

    Avanzini & Giulietti (2012) normalized gain:
        k_AG = (4*pi / T_orb) * (1 + sin(xi)) * lambda_min(J)   [N*m*s]
    Scaled by nominal orbital dipole field B_ref^2 = (B_eq0 * (R_E / a)^3)^2 [T^2]
    to yield k_bdot in A*m^2*s/T for m = -k_bdot * B_dot.
    """
    if orbit_period_s <= 0.0 or semi_major_axis_m <= 0.0:
        raise ValueError("orbit_period_s and semi_major_axis_m must be positive.")
    j = np.asarray(inertia_kgm2, dtype=np.float64)
    lambda_min = float(np.min(np.linalg.eigvalsh(0.5 * (j + j.T))))
    xi = abs(math.sin(inc_rad))
    k_ag = (4.0 * math.pi / orbit_period_s) * (1.0 + xi) * lambda_min
    b_ref = _B_EQ_REF_T * ((_RE_IGRF_M / semi_major_axis_m) ** 3)
    return k_ag / (b_ref * b_ref)


def step_bdot(
    estimate: Estimate,
    state: BdotState,
    detumble_cfg: DetumbleControlConfig,
    mtq_cfg: MagnetorquersConfig,
    gain_Am2_s_T: float,
) -> tuple[BdotOutput, BdotState]:
    """Compute B-dot magnetic dipole command from Estimate only.

    When estimate.b_meas_body_T is None (e.g. during magnetometer blanking),
    holds the previous filtered B_dot and dipole command (ZOH).
    """
    b_meas = estimate.b_meas_body_T
    b_dot_filt = state.b_dot_filt_T_s
    last_b = state.last_b_T
    last_t = state.last_b_t_s
    m_hold = state.m_cmd_hold_Am2

    if b_meas is not None:
        b_now = np.asarray(b_meas, dtype=np.float64)
        t_now = float(estimate.t_s)
        if last_b is not None and last_t is not None:
            dt_meas = t_now - last_t
            if dt_meas > _DT_TOL:
                raw_b_dot = (b_now - last_b) / dt_meas
                alpha = dt_meas / (detumble_cfg.filter_tau_s + dt_meas)
                b_dot_filt = (1.0 - alpha) * b_dot_filt + alpha * raw_b_dot
                last_b = b_now.copy()
                last_t = t_now
        else:
            last_b = b_now.copy()
            last_t = t_now

        m_raw = -gain_Am2_s_T * b_dot_filt
        m_hold, saturated = saturate_dipole(
            m_raw,
            mtq_cfg.max_dipole_Am2,
            direction_preserving=detumble_cfg.direction_preserving_sat,
        )
    else:
        _, saturated = saturate_dipole(
            m_hold,
            mtq_cfg.max_dipole_Am2,
            direction_preserving=detumble_cfg.direction_preserving_sat,
        )

    new_state = BdotState(
        last_b_T=last_b,
        last_b_t_s=last_t,
        b_dot_filt_T_s=b_dot_filt,
        m_cmd_hold_Am2=m_hold,
    )
    out = BdotOutput(
        dipole_cmd_Am2=m_hold.copy(),
        b_dot_filt_T_s=b_dot_filt.copy(),
        saturated=saturated,
    )
    return out, new_state
