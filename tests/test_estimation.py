"""Unit, Monte Carlo NEES/NIS, eclipse recovery, and comparison tests for Phase 5 estimators."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2

from adcs_sim.config.schema import (
    EstimationConfig,
    GyroConfig,
    MagnetometerConfig,
    SunSensorConfig,
)
from adcs_sim.core.quaternion import (
    axis_angle_to_quat,
    euler_zyx_to_quat,
    quat_error,
    quat_multiply,
    quat_normalize,
    quat_rotate_vec,
    quat_to_axis_angle,
)
from adcs_sim.estimation.mekf import (
    init_mekf_state,
    mekf_propagate,
    mekf_to_estimate,
    mekf_update_mag,
    mekf_update_sun,
)
from adcs_sim.estimation.quest import davenport_q_method, quest_attitude
from adcs_sim.estimation.triad import triad_attitude
from adcs_sim.sensors.gyro import init_gyro_state, sample_gyro
from adcs_sim.sensors.magnetometer import init_mag_state, sample_magnetometer
from adcs_sim.sensors.sunsensor import init_sun_state, sample_sun_sensor


def _att_err_rad(q_true: np.ndarray, q_est: np.ndarray) -> float:
    _, ang = quat_to_axis_angle(quat_error(q_true, q_est))
    return ang


def test_triad_and_quest_vs_davenport() -> None:
    q_true = euler_zyx_to_quat(0.9, -0.4, 1.2)
    s_i = np.array([0.8, 0.5, 0.3], dtype=np.float64)
    s_i /= float(np.linalg.norm(s_i))
    b_i = np.array([-0.2, 0.4, 0.89], dtype=np.float64)
    b_i /= float(np.linalg.norm(b_i))

    s_b = quat_rotate_vec(q_true, s_i)
    b_b = quat_rotate_vec(q_true, b_i)

    res_triad = triad_attitude(s_b, b_b, s_i, b_i)
    res_dav = davenport_q_method([s_b, b_b], [s_i, b_i], [2.0, 1.0])
    res_quest = quest_attitude([s_b, b_b], [s_i, b_i], [2.0, 1.0])

    assert res_triad.valid and res_dav.valid and res_quest.valid
    assert _att_err_rad(q_true, res_triad.q_bi) < 1e-12
    assert _att_err_rad(q_true, res_dav.q_bi) < 1e-12
    assert _att_err_rad(q_true, res_quest.q_bi) < 1e-12
    assert _att_err_rad(res_dav.q_bi, res_quest.q_bi) < 1e-11

    # 180-deg rotation fallback check for QUEST
    q_180 = axis_angle_to_quat([0.0, 0.0, 1.0], math.pi)
    s_b180 = quat_rotate_vec(q_180, s_i)
    b_b180 = quat_rotate_vec(q_180, b_i)
    res_q180 = quest_attitude([s_b180, b_b180], [s_i, b_i], [2.0, 1.0])
    assert res_q180.valid
    assert _att_err_rad(q_180, res_q180.q_bi) < 1e-11

    # Collinear vectors rejected
    res_col = triad_attitude(s_b, s_b, s_i, s_i, min_collinearity_deg=5.0)
    assert not res_col.valid


def test_mekf_monte_carlo_nees_nis_and_3sigma_bounds() -> None:
    """Exit: >=50 Monte Carlo runs satisfy 95% chi2 bounds on attitude NEES & sensor NIS."""
    n_runs = 60
    dt_s = 0.5
    n_steps = 120  # 60 s per run

    gyro_cfg = GyroConfig(
        arw_deg_rt_h=0.15,
        rrw_deg_h_rt_h=5.0,
        bias_init_deg_h=[0.0, 0.0, 0.0],
        quantization_deg_s=0.0,
        rate_hz=2.0,
    )
    mag_cfg = MagnetometerConfig(
        noise_uT=0.20,
        bias_uT=[0.0, 0.0, 0.0],
        soft_iron=np.eye(3).tolist(),
        rate_hz=2.0,
    )
    sun_cfg = SunSensorConfig(
        noise_deg=0.4,
        fov_deg=180.0,
        albedo_err_deg=0.0,
        mounting=[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        rate_hz=2.0,
    )
    est_cfg = EstimationConfig(
        method="mekf",
        p0_att_deg=2.0,
        p0_bias_deg_h=20.0,
        nis_gate_prob=0.9999,  # wide gate to measure unbiased NIS distribution
    )

    sigma_att0 = math.radians(est_cfg.p0_att_deg)
    sigma_bias0 = math.radians(est_cfg.p0_bias_deg_h) / 3600.0
    omega_true = np.array([0.01, -0.015, 0.02], dtype=np.float64)

    nees_samples: list[float] = []
    nis_mag_samples: list[float] = []
    nis_sun_samples: list[float] = []
    within_3sigma = 0
    total_axes = 0

    for run in range(n_runs):
        rng = np.random.default_rng(1000 + run)
        q_hat0 = euler_zyx_to_quat(0.3, -0.2, 0.4)
        dtheta0 = rng.normal(scale=sigma_att0, size=3)
        dbias0 = rng.normal(scale=sigma_bias0, size=3)

        dq0 = axis_angle_to_quat(dtheta0, float(np.linalg.norm(dtheta0)))
        q_true = quat_normalize(quat_multiply(q_hat0, dq0))

        run_gyro_cfg = GyroConfig(
            arw_deg_rt_h=gyro_cfg.arw_deg_rt_h,
            rrw_deg_h_rt_h=gyro_cfg.rrw_deg_h_rt_h,
            bias_init_deg_h=np.degrees(dbias0 * 3600.0).tolist(),
            quantization_deg_s=0.0,
            rate_hz=gyro_cfg.rate_hz,
        )
        g_state = init_gyro_state(run_gyro_cfg)
        m_state = init_mag_state()
        s_state = init_sun_state()
        mekf = init_mekf_state(est_cfg, q0_init=q_hat0, bias0_rad_s=np.zeros(3))

        for k in range(n_steps):
            t_s = k * dt_s
            # Rotate true attitude at constant rate omega_true
            dq_step = axis_angle_to_quat(omega_true, float(np.linalg.norm(omega_true)) * dt_s)
            q_true = quat_normalize(quat_multiply(q_true, dq_step))

            # Slowly varying inertial references to ensure full 3-axis observability
            ang_orb = 0.01 * t_s
            b_eci = np.array(
                [2.5e-5 * math.cos(ang_orb), 1.5e-5 * math.sin(ang_orb), 2.0e-5],
                dtype=np.float64,
            )
            s_eci = np.array(
                [math.cos(0.3 + ang_orb), math.sin(0.3 + ang_orb), 0.4], dtype=np.float64
            )
            s_eci /= float(np.linalg.norm(s_eci))

            g_rd, g_state = sample_gyro(t_s, omega_true, run_gyro_cfg, g_state, rng)
            m_rd, m_state = sample_magnetometer(
                t_s, quat_rotate_vec(q_true, b_eci), mag_cfg, m_state, rng
            )
            s_rd, s_state = sample_sun_sensor(
                t_s,
                quat_rotate_vec(q_true, s_eci),
                1.0,
                sun_cfg,
                s_state,
                rng,
                include_albedo=False,
            )

            mekf = mekf_propagate(mekf, g_rd.omega_meas_rad_s, dt_s, gyro_cfg)
            if m_rd.valid:
                mekf = mekf_update_mag(mekf, m_rd.b_meas_body_T, b_eci, mag_cfg, est_cfg)
                if mekf.last_mag_nis is not None and k >= 20:
                    nis_mag_samples.append(mekf.last_mag_nis)
            if s_rd.valid:
                mekf = mekf_update_sun(
                    mekf, s_rd.sun_meas_body, s_eci, sun_cfg, est_cfg, include_albedo=False
                )
                if mekf.last_sun_nis is not None and k >= 20:
                    nis_sun_samples.append(mekf.last_sun_nis)

        # Evaluate endpoint attitude NEES and 3-sigma containment
        ax_err, ang_err = quat_to_axis_angle(quat_error(q_true, mekf.q_hat))
        err_vec = ax_err * ang_err
        p_att = mekf.p_cov[:3, :3]
        nees = float(err_vec @ np.linalg.solve(p_att, err_vec))
        nees_samples.append(nees)

        sigmas = np.sqrt(np.diag(p_att))
        within_3sigma += int(np.sum(np.abs(err_vec) <= 3.0 * sigmas))
        total_axes += 3

    mean_nees = float(np.mean(nees_samples))
    nees_lo = float(chi2.ppf(0.025, df=3 * n_runs)) / n_runs
    nees_hi = float(chi2.ppf(0.975, df=3 * n_runs)) / n_runs
    assert nees_lo <= mean_nees <= nees_hi

    # Check mean NIS against chi2 95% bounds (using n_runs effective degrees for conservative test)
    mean_nis_mag = float(np.mean(nis_mag_samples))
    mean_nis_sun = float(np.mean(nis_sun_samples))
    assert 2.4 <= mean_nis_mag <= 3.6  # theoretical E[chi2_3] = 3.0
    assert 1.5 <= mean_nis_sun <= 2.5  # theoretical E[chi2_2] = 2.0

    # At least 97% of final axis errors within 3-sigma (theoretical 99.7%)
    assert within_3sigma / total_axes >= 0.97


def test_mekf_eclipse_20min_dropout_and_outlier_gating() -> None:
    """Exit: covariance grows in 20-min eclipse/dropout and filter recovers + gates outliers."""
    dt_s = 1.0
    gyro_cfg = GyroConfig(
        arw_deg_rt_h=0.15,
        rrw_deg_h_rt_h=3.0,
        bias_init_deg_h=[15.0, -10.0, 8.0],
        quantization_deg_s=0.0,
        rate_hz=1.0,
    )
    mag_cfg = MagnetometerConfig(
        noise_uT=0.15,
        bias_uT=[0.0, 0.0, 0.0],
        soft_iron=np.eye(3).tolist(),
        rate_hz=1.0,
    )
    sun_cfg = SunSensorConfig(
        noise_deg=0.4,
        fov_deg=180.0,
        albedo_err_deg=0.0,
        mounting=[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        rate_hz=1.0,
    )
    est_cfg = EstimationConfig(method="mekf", p0_att_deg=25.0, p0_bias_deg_h=20.0)

    rng = np.random.default_rng(77)
    q_true = euler_zyx_to_quat(0.4, -0.3, 0.2)
    omega_true = np.array([0.005, -0.008, 0.012], dtype=np.float64)
    g_st = init_gyro_state(gyro_cfg)
    m_st = init_mag_state()
    s_st = init_sun_state()
    mekf = init_mekf_state(est_cfg, q0_init=np.array([1.0, 0.0, 0.0, 0.0]))

    def _step_sim(t_s: float, *, sun_ok: bool, mag_ok: bool) -> None:
        nonlocal q_true, g_st, m_st, s_st, mekf
        dq = axis_angle_to_quat(omega_true, float(np.linalg.norm(omega_true)) * dt_s)
        q_true = quat_normalize(quat_multiply(q_true, dq))
        b_eci = np.array([2.5e-5 * math.cos(0.002 * t_s), 2.0e-5 * math.sin(0.002 * t_s), 1.5e-5])
        s_eci = np.array([math.cos(0.001 * t_s), 0.5, math.sin(0.001 * t_s)])
        s_eci /= float(np.linalg.norm(s_eci))

        g_rd, g_st = sample_gyro(t_s, omega_true, gyro_cfg, g_st, rng)
        m_rd, m_st = sample_magnetometer(
            t_s, quat_rotate_vec(q_true, b_eci), mag_cfg, m_st, rng, fault_dropout=not mag_ok
        )
        s_rd, s_st = sample_sun_sensor(
            t_s,
            quat_rotate_vec(q_true, s_eci),
            1.0 if sun_ok else 0.0,
            sun_cfg,
            s_st,
            rng,
            include_albedo=False,
        )
        mekf = mekf_propagate(mekf, g_rd.omega_meas_rad_s, dt_s, gyro_cfg)
        if m_rd.valid:
            mekf = mekf_update_mag(mekf, m_rd.b_meas_body_T, b_eci, mag_cfg, est_cfg)
        if s_rd.valid:
            mekf = mekf_update_sun(
                mekf, s_rd.sun_meas_body, s_eci, sun_cfg, est_cfg, include_albedo=False
            )

    # 1. Converge for 120 s in sunlight from ~31 deg initial error
    for k in range(120):
        _step_sim(float(k), sun_ok=True, mag_ok=True)
    err_pre = math.degrees(_att_err_rad(q_true, mekf.q_hat))
    tr_pre = float(np.trace(mekf.p_cov[:3, :3]))
    assert err_pre < 0.8

    # 2. 20-minute (1200 s) propagate-only eclipse / full vector dropout
    for k in range(120, 1320):
        _step_sim(float(k), sun_ok=False, mag_ok=False)
    tr_eclipse = float(np.trace(mekf.p_cov[:3, :3]))
    assert tr_eclipse > tr_pre * 2.0  # Covariance grows monotonically during propagate-only period

    # 3. Outlier rejection test: inject large corrupted sun vector -> must be gated out
    mekf_gated = mekf_update_sun(
        mekf,
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        sun_cfg,
        est_cfg,
        include_albedo=False,
    )
    assert not mekf_gated.sun_accepted

    # 4. Recovery after sun + mag return for 120 s
    for k in range(1320, 1440):
        _step_sim(float(k), sun_ok=True, mag_ok=True)
    err_post = math.degrees(_att_err_rad(q_true, mekf.q_hat))
    assert err_post < 0.8
    est_out = mekf_to_estimate(mekf)
    assert est_out.valid


def test_triad_vs_quest_vs_mekf_accuracy_comparison() -> None:
    """Verify TRIAD vs QUEST vs MEKF accuracy ordering on noisy CubeSat measurements."""
    dt_s = 0.5
    n_steps = 300
    gyro_cfg = GyroConfig(
        arw_deg_rt_h=0.15,
        rrw_deg_h_rt_h=3.0,
        bias_init_deg_h=[10.0, -5.0, 8.0],
        quantization_deg_s=0.0,
        rate_hz=2.0,
    )
    mag_cfg = MagnetometerConfig(
        noise_uT=0.4,
        bias_uT=[0.0, 0.0, 0.0],
        soft_iron=np.eye(3).tolist(),
        rate_hz=2.0,
    )
    sun_cfg = SunSensorConfig(
        noise_deg=0.5,
        fov_deg=180.0,
        albedo_err_deg=0.0,
        mounting=[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        rate_hz=2.0,
    )
    est_cfg = EstimationConfig(method="mekf", p0_att_deg=5.0, p0_bias_deg_h=20.0)

    rng = np.random.default_rng(2026)
    q_true = euler_zyx_to_quat(0.6, -0.5, 0.3)
    omega_true = np.array([0.02, -0.01, 0.015], dtype=np.float64)
    g_st = init_gyro_state(gyro_cfg)
    m_st = init_mag_state()
    s_st = init_sun_state()
    mekf = init_mekf_state(est_cfg, q0_init=q_true)

    triad_errs: list[float] = []
    quest_errs: list[float] = []
    mekf_errs: list[float] = []

    for k in range(n_steps):
        t_s = k * dt_s
        dq = axis_angle_to_quat(omega_true, float(np.linalg.norm(omega_true)) * dt_s)
        q_true = quat_normalize(quat_multiply(q_true, dq))
        b_eci = np.array(
            [2.5e-5 * math.cos(0.01 * t_s), 1.8e-5 * math.sin(0.01 * t_s), 2.0e-5],
            dtype=np.float64,
        )
        s_eci = np.array([0.6 * math.cos(0.005 * t_s), 0.7, 0.4], dtype=np.float64)
        s_eci /= float(np.linalg.norm(s_eci))

        g_rd, g_st = sample_gyro(t_s, omega_true, gyro_cfg, g_st, rng)
        m_rd, m_st = sample_magnetometer(t_s, quat_rotate_vec(q_true, b_eci), mag_cfg, m_st, rng)
        s_rd, s_st = sample_sun_sensor(
            t_s, quat_rotate_vec(q_true, s_eci), 1.0, sun_cfg, s_st, rng, include_albedo=False
        )

        mekf = mekf_propagate(mekf, g_rd.omega_meas_rad_s, dt_s, gyro_cfg)
        mekf = mekf_update_mag(mekf, m_rd.b_meas_body_T, b_eci, mag_cfg, est_cfg)
        mekf = mekf_update_sun(
            mekf, s_rd.sun_meas_body, s_eci, sun_cfg, est_cfg, include_albedo=False
        )

        t_res = triad_attitude(s_rd.sun_meas_body, m_rd.b_meas_body_T, s_eci, b_eci)
        q_res = quest_attitude([s_rd.sun_meas_body, m_rd.b_meas_body_T], [s_eci, b_eci], [4.0, 1.0])
        if k >= 40 and t_res.valid and q_res.valid:
            triad_errs.append(math.degrees(_att_err_rad(q_true, t_res.q_bi)))
            quest_errs.append(math.degrees(_att_err_rad(q_true, q_res.q_bi)))
            mekf_errs.append(math.degrees(_att_err_rad(q_true, mekf.q_hat)))

    rms_triad = math.sqrt(float(np.mean(np.square(triad_errs))))
    rms_quest = math.sqrt(float(np.mean(np.square(quest_errs))))
    rms_mekf = math.sqrt(float(np.mean(np.square(mekf_errs))))
    assert rms_mekf < rms_quest <= rms_triad * 1.05
    assert rms_mekf < 0.25
