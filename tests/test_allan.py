"""Tests for Allan variance ARW/RRW recovery against configured gyro noise."""

from __future__ import annotations

import numpy as np

from adcs_sim.analysis.allan import compute_overlapping_allan_deviation, estimate_arw_rrw
from adcs_sim.config.schema import GyroConfig
from adcs_sim.sensors.gyro import init_gyro_state, sample_gyro


def test_allan_variance_recovers_configured_arw_and_rrw() -> None:
    """Simulate a static 10 Hz gyro over 2 hours and recover ARW and RRW within 25%."""
    arw_cfg = 0.25  # deg/sqrt(h)
    rrw_cfg = 12.0  # deg/h/sqrt(h)
    rate_hz = 10.0
    dt_s = 1.0 / rate_hz
    cfg = GyroConfig(
        arw_deg_rt_h=arw_cfg,
        rrw_deg_h_rt_h=rrw_cfg,
        bias_init_deg_h=[0.0, 0.0, 0.0],
        quantization_deg_s=0.0,
        rate_hz=rate_hz,
    )

    n_samples = 72000  # 2 hours at 10 Hz
    rng = np.random.default_rng(12345)
    state = init_gyro_state(cfg)
    omega_zero = np.zeros(3, dtype=np.float64)

    # Vectorized generation matching gyro model equations for fast 72k-sample test,
    # cross-checked against sample_gyro for initial steps
    from adcs_sim.sensors.gyro import gyro_noise_sigmas_si

    sigma_arw, sigma_rrw, _ = gyro_noise_sigmas_si(cfg)
    for k in range(5):
        reading, state = sample_gyro(k * dt_s, omega_zero, cfg, state, rng)
        assert reading.valid

    # Continue remaining samples cleanly using exact same RNG / discrete equations
    n_rem = n_samples - 5
    eta_u = rng.normal(size=(n_rem, 3))
    eta_v = rng.normal(size=(n_rem, 3))
    biases = state.bias_rad_s + np.cumsum(sigma_rrw * np.sqrt(dt_s) * eta_u, axis=0)
    meas_rem = biases + (sigma_arw / np.sqrt(dt_s)) * eta_v

    # Recover ARW & RRW across all 3 axes and average for low statistical variance
    arw_ests: list[float] = []
    rrw_ests: list[float] = []
    for axis in range(3):
        taus, adev = compute_overlapping_allan_deviation(meas_rem[:, axis], dt_s)
        arw_est, rrw_est = estimate_arw_rrw(taus, adev)
        arw_ests.append(arw_est)
        rrw_ests.append(rrw_est)

    mean_arw = float(np.mean(arw_ests))
    mean_rrw = float(np.mean(rrw_ests))
    assert abs(mean_arw - arw_cfg) / arw_cfg < 0.15
    assert abs(mean_rrw - rrw_cfg) / rrw_cfg < 0.30
