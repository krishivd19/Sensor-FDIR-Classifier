"""3-axis gyroscope sensor model with ARW, RRW, turn-on bias, quantization, rate, and latency."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.config.schema import GyroConfig

FloatArray = NDArray[np.float64]

_DEG_TO_RAD: float = math.pi / 180.0
_SEC_PER_HOUR: float = 3600.0
_SQRT_SEC_PER_HOUR: float = 60.0
_RATE_TOL: float = 1e-12


@dataclass(frozen=True)
class GyroReading:
    """Timestamped gyroscope output."""

    t_s: float
    omega_meas_rad_s: FloatArray
    valid: bool
    true_bias_rad_s: FloatArray  # Stored for diagnostics/Allan validation only, never for FSW


@dataclass(frozen=True)
class GyroState:
    """Internal stateful buffer for deterministic gyro simulation."""

    bias_rad_s: FloatArray
    next_sample_t_s: float
    delay_buffer: tuple[tuple[float, FloatArray], ...]
    last_output_rad_s: FloatArray
    has_output: bool = False


def gyro_noise_sigmas_si(cfg: GyroConfig) -> tuple[float, float, float]:
    """Convert gyro config (ARW, RRW, quantization) to SI (rad/sqrt(s), rad/s^(3/2), rad/s)."""
    sigma_arw = cfg.arw_deg_rt_h * _DEG_TO_RAD / _SQRT_SEC_PER_HOUR
    sigma_rrw = cfg.rrw_deg_h_rt_h * _DEG_TO_RAD / (_SEC_PER_HOUR * _SQRT_SEC_PER_HOUR)
    q_step = cfg.quantization_deg_s * _DEG_TO_RAD
    return sigma_arw, sigma_rrw, q_step


def init_gyro_state(cfg: GyroConfig, t0_s: float = 0.0) -> GyroState:
    """Initialize deterministic gyro state from configuration."""
    bias_init = (
        np.asarray(cfg.bias_init_deg_h, dtype=np.float64) * _DEG_TO_RAD / _SEC_PER_HOUR
    )
    return GyroState(
        bias_rad_s=bias_init,
        next_sample_t_s=float(t0_s),
        delay_buffer=(),
        last_output_rad_s=np.zeros(3, dtype=np.float64),
    )


def sample_gyro(
    t_s: float,
    omega_true_rad_s: ArrayLike,
    cfg: GyroConfig,
    state: GyroState,
    rng: np.random.Generator,
    *,
    fault_dropout: bool = False,
    fault_bias_jump_rad_s: ArrayLike | None = None,
) -> tuple[GyroReading, GyroState]:
    """Advance gyro model to t_s, respecting sample rate, RRW, ARW, quantization, and latency."""
    dt_sample = 1.0 / cfg.rate_hz
    sigma_arw, sigma_rrw, q_step = gyro_noise_sigmas_si(cfg)

    bias = state.bias_rad_s.copy()
    if fault_bias_jump_rad_s is not None:
        bias = bias + np.asarray(fault_bias_jump_rad_s, dtype=np.float64)

    queue = list(state.delay_buffer)
    next_t = state.next_sample_t_s
    last_out = state.last_output_rad_s
    has_out = state.has_output

    if t_s + _RATE_TOL >= next_t:
        omega_true = np.asarray(omega_true_rad_s, dtype=np.float64)
        # Advance bias random walk over sample interval
        if sigma_rrw > 0.0:
            bias = bias + sigma_rrw * math.sqrt(dt_sample) * rng.normal(size=3)

        # White rate noise (ARW)
        noise = (sigma_arw / math.sqrt(dt_sample)) * rng.normal(size=3) if sigma_arw > 0.0 else 0.0
        raw = omega_true + bias + noise
        if q_step > 0.0:
            raw = np.round(raw / q_step) * q_step

        ready_t = t_s + cfg.latency_s
        queue.append((ready_t, np.asarray(raw, dtype=np.float64)))
        while next_t <= t_s + _RATE_TOL:
            next_t += dt_sample

    # Release any measurements whose latency has elapsed
    remaining: list[tuple[float, FloatArray]] = []
    for ready_t, val in queue:
        if ready_t <= t_s + _RATE_TOL:
            last_out = val
            has_out = True
        else:
            remaining.append((ready_t, val))

    if fault_dropout:
        reading = GyroReading(
            t_s=t_s,
            omega_meas_rad_s=np.zeros(3, dtype=np.float64),
            valid=False,
            true_bias_rad_s=bias,
        )
    else:
        reading = GyroReading(
            t_s=t_s,
            omega_meas_rad_s=last_out.copy(),
            valid=has_out,
            true_bias_rad_s=bias,
        )

    new_state = GyroState(
        bias_rad_s=bias,
        next_sample_t_s=next_t,
        delay_buffer=tuple(remaining),
        last_output_rad_s=last_out,
        has_output=has_out,
    )
    return reading, new_state
