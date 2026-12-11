"""Magnetorquer actuator model: dipole saturation, PWM duty windowing, and tau = m x B."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.config.schema import MagnetorquersConfig

FloatArray = NDArray[np.float64]

_MS_TO_S: float = 1.0e-3
_RATIO_TOL: float = 1e-12


@dataclass(frozen=True)
class MtqOutput:
    """Magnetorquer actuation result at time t_s."""

    dipole_actual_Am2: FloatArray
    torque_body_Nm: FloatArray
    active: bool
    saturated: bool


def mtq_is_active(t_s: float, cfg: MagnetorquersConfig) -> bool:
    """Return True if t_s falls inside the magnetorquer active window (blanking mag)."""
    act_s = cfg.actuate_ms * _MS_TO_S
    settle_s = cfg.settle_ms * _MS_TO_S
    samp_s = cfg.sample_ms * _MS_TO_S
    cycle_s = act_s + settle_s + samp_s
    phase_s = t_s % cycle_s
    return phase_s < (act_s + settle_s - _RATIO_TOL)


def saturate_dipole(
    m_cmd_Am2: ArrayLike,
    max_dipole_Am2: ArrayLike,
    *,
    direction_preserving: bool = True,
) -> tuple[FloatArray, bool]:
    """Saturate dipole vector against per-axis limits."""
    cmd = np.asarray(m_cmd_Am2, dtype=np.float64)
    lim = np.asarray(max_dipole_Am2, dtype=np.float64)
    if cmd.shape != (3,) or lim.shape != (3,):
        raise ValueError("m_cmd_Am2 and max_dipole_Am2 must have shape (3,).")

    zero_mask = lim <= 0.0
    clipped_zero = np.where(zero_mask, 0.0, cmd)

    if not direction_preserving:
        out = np.clip(clipped_zero, -lim, lim)
        saturated = bool(np.any(np.abs(cmd) > lim + _RATIO_TOL))
        return np.asarray(out, dtype=np.float64), saturated

    ratios = np.where(lim > 0.0, np.abs(clipped_zero) / np.maximum(lim, _RATIO_TOL), 0.0)
    max_ratio = float(np.max(ratios))
    saturated = bool(max_ratio > 1.0 + _RATIO_TOL or np.any(np.abs(cmd[zero_mask]) > _RATIO_TOL))
    out = clipped_zero / max_ratio if max_ratio > 1.0 else clipped_zero
    return np.asarray(out, dtype=np.float64), saturated


def command_magnetorquer(
    t_s: float,
    m_cmd_Am2: ArrayLike,
    b_true_body_T: ArrayLike,
    cfg: MagnetorquersConfig,
    *,
    direction_preserving: bool = True,
    pwm_levels: int | None = None,
    enforce_duty_window: bool = True,
) -> MtqOutput:
    """Compute realized magnetorquer dipole and torque m x B in Body frame."""
    active = mtq_is_active(t_s, cfg) if enforce_duty_window else True
    m_sat, saturated = saturate_dipole(
        m_cmd_Am2, cfg.max_dipole_Am2, direction_preserving=direction_preserving
    )

    if pwm_levels is not None and pwm_levels >= 1:
        lim = np.asarray(cfg.max_dipole_Am2, dtype=np.float64)
        safe_lim = np.maximum(lim, _RATIO_TOL)
        duty = np.clip(m_sat / safe_lim, -1.0, 1.0)
        quant_duty = np.round(duty * pwm_levels) / pwm_levels
        m_sat = np.where(lim > 0.0, quant_duty * lim, 0.0)

    m_realized = m_sat if active else np.zeros(3, dtype=np.float64)

    b_vec = np.asarray(b_true_body_T, dtype=np.float64)
    torque = np.asarray(np.cross(m_realized, b_vec), dtype=np.float64)
    return MtqOutput(
        dipole_actual_Am2=m_realized,
        torque_body_Nm=torque,
        active=active,
        saturated=saturated,
    )
