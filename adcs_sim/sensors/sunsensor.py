"""Multi-head coarse/fine Sun sensor model with FOV mask, albedo error, and eclipse dropout."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.config.schema import SunSensorConfig

FloatArray = NDArray[np.float64]

_DEG_TO_RAD: float = math.pi / 180.0
_NORM_TOL: float = 1e-12
_RATE_TOL: float = 1e-12
_MIN_SUNLIT_FRAC: float = 0.05


@dataclass(frozen=True)
class SunReading:
    """Timestamped sun sensor output (unit vector in Body frame)."""

    t_s: float
    sun_meas_body: FloatArray
    valid: bool
    in_eclipse: bool
    active_head_idx: int | None


@dataclass(frozen=True)
class SunSensorState:
    """Internal stateful buffer for sun sensor rate/latency."""

    next_sample_t_s: float
    delay_buffer: tuple[tuple[float, FloatArray, int | None], ...]
    last_output_unit: FloatArray
    last_head_idx: int | None
    has_output: bool


def init_sun_state(t0_s: float = 0.0) -> SunSensorState:
    """Initialize sun sensor state."""
    return SunSensorState(
        next_sample_t_s=float(t0_s),
        delay_buffer=(),
        last_output_unit=np.zeros(3, dtype=np.float64),
        last_head_idx=None,
        has_output=False,
    )


def _perturb_unit_vector(
    unit_vec: FloatArray,
    sigma_rad: float,
    rng: np.random.Generator,
) -> FloatArray:
    """Perturb unit_vec orthogonally by small Gaussian angle of std sigma_rad."""
    if sigma_rad <= 0.0:
        return np.array(unit_vec, dtype=np.float64, copy=True)
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(unit_vec[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    t1 = np.cross(unit_vec, ref)
    t1 /= float(np.linalg.norm(t1))
    t2 = np.cross(unit_vec, t1)
    d1, d2 = rng.normal(scale=sigma_rad, size=2)
    perturbed = unit_vec + float(d1) * t1 + float(d2) * t2
    return np.asarray(perturbed / float(np.linalg.norm(perturbed)), dtype=np.float64)


def sample_sun_sensor(
    t_s: float,
    sun_true_body: ArrayLike,
    sunlit_frac: float,
    cfg: SunSensorConfig,
    state: SunSensorState,
    rng: np.random.Generator,
    *,
    include_albedo: bool = True,
    fault_stuck_vec: ArrayLike | None = None,
    fault_dropout: bool = False,
) -> tuple[SunReading, SunSensorState]:
    """Sample multi-head sun sensor; returns zero & valid=False in eclipse or outside FOV."""
    in_eclipse = sunlit_frac <= _MIN_SUNLIT_FRAC
    if fault_dropout or (in_eclipse and fault_stuck_vec is None):
        next_t = state.next_sample_t_s
        dt_sample = 1.0 / cfg.rate_hz
        while next_t <= t_s + _RATE_TOL:
            next_t += dt_sample
        new_state = SunSensorState(
            next_sample_t_s=next_t,
            delay_buffer=(),
            last_output_unit=np.zeros(3, dtype=np.float64),
            last_head_idx=None,
            has_output=False,
        )
        return (
            SunReading(
                t_s=t_s,
                sun_meas_body=np.zeros(3, dtype=np.float64),
                valid=False,
                in_eclipse=in_eclipse,
                active_head_idx=None,
            ),
            new_state,
        )

    if fault_stuck_vec is not None:
        stuck = np.asarray(fault_stuck_vec, dtype=np.float64)
        stuck = stuck / float(np.linalg.norm(stuck))
        return (
            SunReading(
                t_s=t_s,
                sun_meas_body=stuck,
                valid=True,
                in_eclipse=in_eclipse,
                active_head_idx=0,
            ),
            state,
        )

    dt_sample = 1.0 / cfg.rate_hz
    queue = list(state.delay_buffer)
    next_t = state.next_sample_t_s
    last_out = state.last_output_unit
    last_idx = state.last_head_idx
    has_out = state.has_output

    if t_s + _RATE_TOL >= next_t:
        s_true = np.asarray(sun_true_body, dtype=np.float64)
        s_norm = float(np.linalg.norm(s_true))
        if s_norm <= _NORM_TOL:
            raise ValueError("sun_true_body must be non-zero.")
        s_unit = s_true / s_norm

        half_fov_rad = 0.5 * cfg.fov_deg * _DEG_TO_RAD
        best_idx: int | None = None
        best_angle = math.pi
        for idx, boresight in enumerate(cfg.mounting):
            b_vec = np.asarray(boresight, dtype=np.float64)
            cos_ang = max(-1.0, min(1.0, float(np.dot(b_vec, s_unit))))
            ang = math.acos(cos_ang)
            if ang <= half_fov_rad and ang < best_angle:
                best_angle = ang
                best_idx = idx

        if best_idx is not None:
            sigma_noise = cfg.noise_deg * _DEG_TO_RAD
            sigma_alb = cfg.albedo_err_deg * _DEG_TO_RAD if include_albedo else 0.0
            sigma_tot = math.hypot(sigma_noise, sigma_alb)
            meas = _perturb_unit_vector(s_unit, sigma_tot, rng)
            queue.append((t_s + cfg.latency_s, meas, best_idx))
        else:
            queue.append((t_s + cfg.latency_s, np.zeros(3, dtype=np.float64), None))

        while next_t <= t_s + _RATE_TOL:
            next_t += dt_sample

    remaining: list[tuple[float, FloatArray, int | None]] = []
    for ready_t, val, head_idx in queue:
        if ready_t <= t_s + _RATE_TOL:
            last_out = val
            last_idx = head_idx
            has_out = head_idx is not None
        else:
            remaining.append((ready_t, val, head_idx))

    reading = SunReading(
        t_s=t_s,
        sun_meas_body=last_out.copy() if has_out else np.zeros(3, dtype=np.float64),
        valid=has_out,
        in_eclipse=in_eclipse,
        active_head_idx=last_idx if has_out else None,
    )
    new_state = SunSensorState(
        next_sample_t_s=next_t,
        delay_buffer=tuple(remaining),
        last_output_unit=last_out,
        last_head_idx=last_idx,
        has_output=has_out,
    )
    return reading, new_state
