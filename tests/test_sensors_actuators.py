"""Unit and statistical tests for Phase 3 sensors, actuators, and torque allocation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from adcs_sim.actuators.allocation import allocate_wheel_torques
from adcs_sim.actuators.magnetorquer import command_magnetorquer, mtq_is_active
from adcs_sim.actuators.reaction_wheel import (
    init_wheel_state,
    step_reaction_wheels,
    wheel_spin_axes,
)
from adcs_sim.config.schema import (
    GyroConfig,
    MagnetometerConfig,
    MagnetorquersConfig,
    SunSensorConfig,
    WheelFrictionConfig,
    WheelsConfig,
)
from adcs_sim.sensors.gyro import gyro_noise_sigmas_si, init_gyro_state, sample_gyro
from adcs_sim.sensors.magnetometer import init_mag_state, sample_magnetometer
from adcs_sim.sensors.sunsensor import init_sun_state, sample_sun_sensor


def test_gyro_statistical_mean_std_quantization_and_latency() -> None:
    cfg = GyroConfig(
        arw_deg_rt_h=0.3,
        rrw_deg_h_rt_h=0.0,
        bias_init_deg_h=[36.0, -18.0, 9.0],
        quantization_deg_s=0.0,
        rate_hz=20.0,
        latency_s=0.1,
    )
    sigma_arw, _, _ = gyro_noise_sigmas_si(cfg)
    expected_std = sigma_arw * math.sqrt(cfg.rate_hz)
    expected_bias = np.radians(np.array([36.0, -18.0, 9.0])) / 3600.0
    omega_true = np.array([0.05, -0.02, 0.01], dtype=np.float64)

    rng = np.random.default_rng(7)
    state = init_gyro_state(cfg)
    dt = 1.0 / cfg.rate_hz
    samples: list[np.ndarray] = []
    for k in range(2000):
        t = k * dt
        rd, state = sample_gyro(t, omega_true, cfg, state, rng)
        if t < 0.1 - 1e-12:
            assert not rd.valid
        else:
            assert rd.valid
            samples.append(rd.omega_meas_rad_s)

    arr = np.asarray(samples)
    np.testing.assert_allclose(
        np.mean(arr, axis=0),
        omega_true + expected_bias,
        atol=4.0 * expected_std / math.sqrt(len(arr)),
    )
    np.testing.assert_allclose(np.std(arr, axis=0), expected_std, rtol=0.08)

    # Quantization check
    cfg_q = GyroConfig(
        arw_deg_rt_h=0.0,
        rrw_deg_h_rt_h=0.0,
        bias_init_deg_h=[0.0, 0.0, 0.0],
        quantization_deg_s=0.1,
        rate_hz=10.0,
    )
    rd_q, _ = sample_gyro(
        0.0, [math.radians(0.14), math.radians(-0.26), 0.0], cfg_q, init_gyro_state(cfg_q), rng
    )
    np.testing.assert_allclose(
        np.degrees(rd_q.omega_meas_rad_s), [0.1, -0.3, 0.0], atol=1e-12
    )


def test_magnetometer_statistics_and_mtq_blanking() -> None:
    soft = [[1.02, 0.01, 0.0], [0.0, 0.98, -0.01], [0.005, 0.0, 1.01]]
    cfg = MagnetometerConfig(
        noise_uT=0.2,
        bias_uT=[1.5, -0.8, 0.4],
        soft_iron=soft,
        rate_hz=10.0,
    )
    mtq_cfg = MagnetorquersConfig(max_dipole_Am2=[0.2, 0.2, 0.2], actuate_ms=800.0, sample_ms=200.0)
    b_true = np.array([25e-6, -10e-6, 15e-6], dtype=np.float64)
    expected_mean = np.asarray(soft) @ b_true + np.array([1.5, -0.8, 0.4]) * 1e-6

    rng = np.random.default_rng(11)
    state = init_mag_state()
    dt = 0.1
    valid_samples: list[np.ndarray] = []
    for k in range(3000):
        t = k * dt
        active = mtq_is_active(t, mtq_cfg)
        rd, state = sample_magnetometer(t, b_true, cfg, state, rng, mtq_active=active)
        if active:
            assert not rd.valid and rd.blanked
        else:
            assert rd.valid and not rd.blanked
            valid_samples.append(rd.b_meas_body_T)

    arr = np.asarray(valid_samples)
    assert len(arr) == 600  # 20% sample window over 3000 steps
    np.testing.assert_allclose(np.mean(arr, axis=0), expected_mean, atol=3.0e-8)
    np.testing.assert_allclose(np.std(arr, axis=0), 0.2e-6, rtol=0.10)


def test_sun_sensor_fov_eclipse_albedo_and_stats() -> None:
    cfg = SunSensorConfig(
        noise_deg=0.5,
        fov_deg=90.0,  # half-cone = 45 deg
        albedo_err_deg=0.8,
        mounting=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        rate_hz=10.0,
    )
    rng = np.random.default_rng(99)
    state = init_sun_state()

    # Eclipse -> invalid zero output
    rd_ecl, state = sample_sun_sensor(0.0, [0.0, 0.0, 1.0], 0.0, cfg, state, rng)
    assert not rd_ecl.valid and rd_ecl.in_eclipse
    np.testing.assert_allclose(rd_ecl.sun_meas_body, 0.0)

    # Outside all FOVs (-Z sun) -> invalid
    rd_fov, state = sample_sun_sensor(0.1, [0.0, 0.0, -1.0], 1.0, cfg, state, rng)
    assert not rd_fov.valid

    # Sun near +X -> selects head 1, statistical angular error matches noise_deg + albedo
    s_true = np.array([1.0, 0.1, 0.0], dtype=np.float64)
    s_true /= float(np.linalg.norm(s_true))
    angles_deg: list[float] = []
    for k in range(2, 1002):
        rd, state = sample_sun_sensor(k * 0.1, s_true, 1.0, cfg, state, rng, include_albedo=True)
        assert rd.valid and rd.active_head_idx == 1
        cos_a = max(-1.0, min(1.0, float(np.dot(rd.sun_meas_body, s_true))))
        angles_deg.append(math.degrees(math.acos(cos_a)))
    # 2D orthogonal Gaussian angle has Rayleigh RMS = sqrt(2) * sigma_axis
    expected_rms_deg = math.sqrt(2.0) * math.hypot(cfg.noise_deg, cfg.albedo_err_deg)
    rms_deg = math.sqrt(float(np.mean(np.square(angles_deg))))
    assert rms_deg == pytest.approx(expected_rms_deg, rel=0.10)


def test_reaction_wheel_limits_lag_friction_and_allocation() -> None:
    cfg = WheelsConfig(
        config="pyramid4",
        pyramid_angle_deg=26.57,
        max_torque_Nm=0.002,
        max_momentum_Nms=0.015,
        inertia_kgm2=2.0e-5,
        friction=WheelFrictionConfig(coulomb_Nm=2.0e-5, viscous_Nms=1.0e-6),
        motor_tau_s=0.05,
        null_space_gain_1_s=0.5,
        bias_momentum_Nms=0.005,
    )
    axes = wheel_spin_axes(cfg)
    assert axes.shape == (3, 4)

    # 1. Feasible body torque reproduction (nominal 4 wheels)
    tau_desired = np.array([0.0012, -0.0008, 0.0010], dtype=np.float64)
    alloc = allocate_wheel_torques(tau_desired, axes, cfg)
    assert alloc.feasible and not alloc.saturated and alloc.full_3axis_authority
    np.testing.assert_allclose(alloc.achieved_bus_torque_Nm, tau_desired, atol=1e-12)

    # 2. Null-space biasing adds zero body torque while biasing wheels away from zero
    alloc_null = allocate_wheel_torques(
        np.zeros(3), axes, cfg, h_wheels_Nms=np.zeros(4)
    )
    np.testing.assert_allclose(alloc_null.achieved_bus_torque_Nm, 0.0, atol=1e-12)
    assert float(np.linalg.norm(alloc_null.tau_wheel_cmd_Nm)) > 1e-4

    # 3. Wheel failure axis removal (3 of 4 remaining still retains 3-axis authority!)
    mask_fail = np.array([True, False, True, True])
    alloc_3 = allocate_wheel_torques([0.0005, 0.0004, -0.0003], axes, cfg, active_mask=mask_fail)
    assert alloc_3.tau_wheel_cmd_Nm[1] == 0.0
    assert alloc_3.full_3axis_authority and alloc_3.feasible
    np.testing.assert_allclose(
        alloc_3.achieved_bus_torque_Nm, [0.0005, 0.0004, -0.0003], atol=1e-12
    )

    # 2 failed wheels -> rank < 3
    alloc_2 = allocate_wheel_torques(
        [0.001, 0.0, 0.0], axes, cfg, active_mask=[True, False, True, False]
    )
    assert not alloc_2.full_3axis_authority

    # 4. Torque & momentum saturation + motor lag + friction braking
    w_state = init_wheel_state(cfg)
    # Over-torque command triggers torque_saturated and ramps up with motor lag
    w_state, _, _ = step_reaction_wheels(w_state, [0.01, 0.0, 0.0, 0.0], 0.05, cfg)
    assert w_state.any_torque_saturated
    assert 0.001 < w_state.tau_motor_Nm[0] < 0.002

    # Drive wheel 0 to momentum saturation
    for _ in range(400):
        w_state, _, _ = step_reaction_wheels(w_state, [0.002, 0.0, 0.0, 0.0], 0.05, cfg)
    assert w_state.any_momentum_saturated
    assert w_state.h_wheels_Nms[0] == pytest.approx(cfg.max_momentum_Nms, abs=1e-12)


def test_magnetorquer_saturation_pwm_and_duty_window() -> None:
    cfg = MagnetorquersConfig(max_dipole_Am2=[0.2, 0.2, 0.1], actuate_ms=800.0, sample_ms=200.0)
    b_body = np.array([2.0e-5, 1.0e-5, -1.5e-5], dtype=np.float64)

    # Direction-preserving saturation scales [0.4, 0.2, 0.0] by 0.5 -> [0.2, 0.1, 0.0]
    out = command_magnetorquer(0.1, [0.4, 0.2, 0.0], b_body, cfg, direction_preserving=True)
    assert out.active and out.saturated
    np.testing.assert_allclose(out.dipole_actual_Am2, [0.2, 0.1, 0.0], atol=1e-12)
    np.testing.assert_allclose(out.torque_body_Nm, np.cross([0.2, 0.1, 0.0], b_body), atol=1e-16)

    # Quiet sampling window -> zero dipole and zero torque
    out_quiet = command_magnetorquer(0.85, [0.1, 0.1, 0.05], b_body, cfg)
    assert not out_quiet.active
    np.testing.assert_allclose(out_quiet.dipole_actual_Am2, 0.0)
    np.testing.assert_allclose(out_quiet.torque_body_Nm, 0.0)
