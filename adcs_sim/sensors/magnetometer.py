"""3-axis magnetometer sensor model with soft-iron, hard-iron bias, noise, and MTQ blanking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.config.schema import MagnetometerConfig

FloatArray = NDArray[np.float64]

_UT_TO_T: float = 1.0e-6
_RATE_TOL: float = 1e-12


@dataclass(frozen=True)
class MagReading:
    """Timestamped magnetometer measurement."""

    t_s: float
    b_meas_body_T: FloatArray
    valid: bool
    blanked: bool


@dataclass(frozen=True)
class MagState:
    """Internal stateful buffer for magnetometer rate/latency."""

    next_sample_t_s: float
    delay_buffer: tuple[tuple[float, FloatArray], ...]
    last_output_T: FloatArray
    has_output: bool


def init_mag_state(t0_s: float = 0.0) -> MagState:
    """Initialize magnetometer simulation state."""
    return MagState(
        next_sample_t_s=float(t0_s),
        delay_buffer=(),
        last_output_T=np.zeros(3, dtype=np.float64),
        has_output=False,
    )


def sample_magnetometer(
    t_s: float,
    b_true_body_T: ArrayLike,
    cfg: MagnetometerConfig,
    state: MagState,
    rng: np.random.Generator,
    *,
    mtq_active: bool = False,
    fault_dropout: bool = False,
) -> tuple[MagReading, MagState]:
    """Sample magnetometer in Body frame (Tesla); blanked while magnetorquers are active."""
    if fault_dropout or mtq_active:
        # While torquers are energized, magnetometer is blanked (invalid reading)
        next_t = state.next_sample_t_s
        dt_sample = 1.0 / cfg.rate_hz
        while next_t <= t_s + _RATE_TOL:
            next_t += dt_sample
        new_state = MagState(
            next_sample_t_s=next_t,
            delay_buffer=state.delay_buffer,
            last_output_T=state.last_output_T,
            has_output=state.has_output,
        )
        return (
            MagReading(
                t_s=t_s,
                b_meas_body_T=np.zeros(3, dtype=np.float64),
                valid=False,
                blanked=mtq_active,
            ),
            new_state,
        )

    dt_sample = 1.0 / cfg.rate_hz
    queue = list(state.delay_buffer)
    next_t = state.next_sample_t_s
    last_out = state.last_output_T
    has_out = state.has_output

    if t_s + _RATE_TOL >= next_t:
        b_true = np.asarray(b_true_body_T, dtype=np.float64)
        soft_iron = np.asarray(cfg.soft_iron, dtype=np.float64)
        bias_T = np.asarray(cfg.bias_uT, dtype=np.float64) * _UT_TO_T
        sigma_T = cfg.noise_uT * _UT_TO_T
        noise = sigma_T * rng.normal(size=3) if sigma_T > 0.0 else 0.0
        meas = soft_iron @ b_true + bias_T + noise
        queue.append((t_s + cfg.latency_s, np.asarray(meas, dtype=np.float64)))
        while next_t <= t_s + _RATE_TOL:
            next_t += dt_sample

    remaining: list[tuple[float, FloatArray]] = []
    for ready_t, val in queue:
        if ready_t <= t_s + _RATE_TOL:
            last_out = val
            has_out = True
        else:
            remaining.append((ready_t, val))

    reading = MagReading(
        t_s=t_s,
        b_meas_body_T=last_out.copy(),
        valid=has_out,
        blanked=False,
    )
    new_state = MagState(
        next_sample_t_s=next_t,
        delay_buffer=tuple(remaining),
        last_output_T=last_out,
        has_output=has_out,
    )
    return reading, new_state
