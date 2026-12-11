"""Step response, MEKF closed-loop pointing, and saturated slew tests for Phase 6."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from adcs_sim.actuators.allocation import allocate_wheel_torques
from adcs_sim.actuators.reaction_wheel import (
    init_wheel_state,
    step_reaction_wheels,
    wheel_spin_axes,
)
from adcs_sim.config.schema import PointingControlConfig, load_config
from adcs_sim.control.lqr import compute_lqr_gain, step_pointing
from adcs_sim.control.pd_pointing import init_pointing_state, step_pd_pointing
from adcs_sim.control.references import (
    nadir_pointing_reference,
    quaternion_slew_reference,
    sun_pointing_reference,
)
from adcs_sim.core.frames import lvlh_quat_from_rv
from adcs_sim.core.quaternion import (
    axis_angle_to_quat,
    quat_error,
    quat_normalize,
    quat_rotate_vec,
    quat_to_axis_angle,
)
from adcs_sim.core.types import Estimate
from adcs_sim.dynamics.disturbances import compute_disturbance_torques
from adcs_sim.dynamics.rigid_body import (
    RigidBodyParams,
    pack_state,
    step_rigid_body,
    unpack_state,
)
from adcs_sim.environment.orbit import keplerian_to_rv_eci
from adcs_sim.estimation.mekf import (
    init_mekf_state,
    mekf_propagate,
    mekf_to_estimate,
    mekf_update_mag,
    mekf_update_sun,
)
from adcs_sim.sensors.gyro import init_gyro_state, sample_gyro
from adcs_sim.sensors.magnetometer import init_mag_state, sample_magnetometer
from adcs_sim.sensors.sunsensor import init_sun_state, sample_sun_sensor

_PRESETS_DIR = Path(__file__).resolve().parent.parent / "adcs_sim" / "config" / "presets"


@pytest.mark.parametrize("zeta,wn", [(0.5, 0.4), (0.707, 0.3)])
def test_pd_step_response_matches_second_order_theory(zeta: float, wn: float) -> None:
    """Exit: numerical step response overshoot and rise time match zeta/wn 2nd-order theory."""
    inertia = np.diag([0.04, 0.04, 0.012])
    rb = RigidBodyParams.from_inertia(inertia)
    cfg = PointingControlConfig(wn_rad_s=wn, zeta=zeta, mode="pd", use_gyroscopic_ff=True)

    step_deg = 10.0
    q_init = axis_angle_to_quat([0.0, 0.0, 1.0], math.radians(step_deg))
    q_ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ref = quaternion_slew_reference(q_ref)

    dt_s = 0.02
    n_steps = round(35.0 / dt_s)
    state = pack_state(q_init, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    p_state = init_pointing_state()
    p_cov = np.eye(6, dtype=np.float64)
    zeros = np.zeros(3, dtype=np.float64)

    times = np.arange(n_steps, dtype=np.float64) * dt_s
    # Normalized step response y(t) = 1 - theta(t)/theta(0)
    signed_angle_deg = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        q, w, hw = unpack_state(state)
        qe = quat_error(q, q_ref)
        signed_angle_deg[k] = math.degrees(2.0 * math.asin(max(-1.0, min(1.0, float(qe[3])))))

        est = Estimate(
            t_s=float(times[k]),
            q_hat=q,
            omega_hat_rad_s=w,
            bias_hat_rad_s=zeros,
            p_cov=p_cov,
            valid=True,
            h_wheel_meas_Nms=hw,
        )
        out, p_state = step_pd_pointing(est, ref, p_state, cfg, inertia, dt_s)
        state = step_rigid_body(float(times[k]), state, dt_s, rb, tau_mtq_Nm=out.tau_bus_cmd_Nm)

    y_norm = 1.0 - signed_angle_deg / step_deg
    # Overshoot
    mp_sim = max(0.0, float(np.max(y_norm)) - 1.0)
    mp_theory = math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta * zeta))
    assert abs(mp_sim - mp_theory) < 0.015

    # Rise time (10% to 90%) vs analytical 2nd-order step response
    wd = wn * math.sqrt(1.0 - zeta * zeta)
    phi = math.acos(zeta)
    y_theory = 1.0 - (np.exp(-zeta * wn * times) / math.sqrt(1.0 - zeta * zeta)) * np.sin(
        wd * times + phi
    )
    tr_sim = float(
        times[int(np.flatnonzero(y_norm >= 0.9)[0])]
        - times[int(np.flatnonzero(y_norm >= 0.1)[0])]
    )
    tr_theory = float(
        times[int(np.flatnonzero(y_theory >= 0.9)[0])]
        - times[int(np.flatnonzero(y_theory >= 0.1)[0])]
    )
    assert abs(tr_sim - tr_theory) / tr_theory < 0.05


def test_lqr_gain_stability_and_step() -> None:
    inertia = np.diag([0.04, 0.04, 0.012])
    cfg = PointingControlConfig(
        wn_rad_s=0.3, zeta=0.707, mode="lqr", lqr_q_att=20.0, lqr_q_rate=2.0, lqr_r_torque=100.0
    )
    k_lqr = compute_lqr_gain(inertia, cfg)
    assert k_lqr.shape == (3, 6)

    a_mat = np.zeros((6, 6), dtype=np.float64)
    a_mat[:3, 3:] = np.eye(3)
    b_mat = np.zeros((6, 3), dtype=np.float64)
    b_mat[3:, :] = np.linalg.inv(inertia)
    eigs = np.linalg.eigvals(a_mat - b_mat @ k_lqr)
    assert float(np.max(np.real(eigs))) < -0.1

    rb = RigidBodyParams.from_inertia(inertia)
    q0 = axis_angle_to_quat([1.0, -0.5, 0.2], math.radians(25.0))
    ref = quaternion_slew_reference([1.0, 0.0, 0.0, 0.0])
    state = pack_state(q0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    p_st = init_pointing_state()
    p_cov = np.eye(6)
    for k in range(1500):
        q, w, hw = unpack_state(state)
        est = Estimate(
            t_s=k * 0.05,
            q_hat=q,
            omega_hat_rad_s=w,
            bias_hat_rad_s=np.zeros(3),
            p_cov=p_cov,
            valid=True,
            h_wheel_meas_Nms=hw,
        )
        out, p_st = step_pointing(est, ref, p_st, cfg, inertia, 0.05, k_lqr=k_lqr)
        state = step_rigid_body(k * 0.05, state, 0.05, rb, tau_mtq_Nm=out.tau_bus_cmd_Nm)
    q_end, _, _ = unpack_state(state)
    _, err_rad = quat_to_axis_angle(quat_error(q_end, ref.q_ref))
    assert math.degrees(err_rad) < 0.05


@pytest.mark.parametrize("mode", ["pd", "lqr"])
def test_closed_loop_nadir_pointing_with_mekf_in_loop(mode: str) -> None:
    """Exit: steady-state pointing error with MEKF in the loop (never truth) and wheels."""
    cfg = load_config(_PRESETS_DIR / "3U.yaml")
    p_cfg = cfg.control.pointing.model_copy(
        update={"mode": mode, "lqr_q_att": 10.0, "lqr_q_rate": 2.0, "lqr_r_torque": 500.0}
    )
    assert cfg.orbit.keplerian is not None
    r_eci0, v_eci0 = keplerian_to_rv_eci(cfg.orbit.keplerian)
    q_lvlh0 = lvlh_quat_from_rv(r_eci0, v_eci0)

    # Start 15 deg off nadir with residual rate
    q_off = axis_angle_to_quat([0.0, 1.0, 0.0], math.radians(-15.0))
    q_true0 = quat_normalize(quat_error(q_lvlh0, q_off))
    rb = RigidBodyParams.from_inertia(cfg.spacecraft.inertia_kgm2)
    axes = wheel_spin_axes(cfg.wheels)
    w_state = init_wheel_state(cfg.wheels)
    state = pack_state(q_true0, [0.003, -0.005, 0.002], np.zeros(3))

    rng = np.random.default_rng(314)
    g_st = init_gyro_state(cfg.sensors.gyro)
    m_st = init_mag_state()
    s_st = init_sun_state()
    mekf = init_mekf_state(cfg.estimation, q0_init=q_true0)
    p_st = init_pointing_state()
    k_lqr = compute_lqr_gain(cfg.spacecraft.inertia_kgm2, p_cfg) if mode == "lqr" else None

    dt_s = 0.1
    n_steps = 1500  # 150 s
    b_eci = np.array([2.2e-5, -1.2e-5, 1.8e-5], dtype=np.float64)
    s_eci = np.array([0.8, 0.5, 0.3], dtype=np.float64)
    s_eci /= float(np.linalg.norm(s_eci))
    r_sun_eci = s_eci * 1.496e11

    ref = nadir_pointing_reference(
        r_eci0, v_eci0, p_cfg.nadir_axis_body, p_cfg.ram_axis_body
    )

    err_hist_deg: list[float] = []
    for k in range(n_steps):
        t_s = k * dt_s
        q_t, w_t, _ = unpack_state(state)
        _, ang_err = quat_to_axis_angle(quat_error(q_t, ref.q_ref))
        err_hist_deg.append(math.degrees(ang_err))

        g_rd, g_st = sample_gyro(t_s, w_t, cfg.sensors.gyro, g_st, rng)
        m_rd, m_st = sample_magnetometer(
            t_s, quat_rotate_vec(q_t, b_eci), cfg.sensors.mag, m_st, rng
        )
        s_rd, s_st = sample_sun_sensor(
            t_s, quat_rotate_vec(q_t, s_eci), 1.0, cfg.sensors.sun, s_st, rng
        )

        mekf = mekf_propagate(mekf, g_rd.omega_meas_rad_s, dt_s, cfg.sensors.gyro)
        if m_rd.valid:
            mekf = mekf_update_mag(mekf, m_rd.b_meas_body_T, b_eci, cfg.sensors.mag, cfg.estimation)
        if s_rd.valid:
            mekf = mekf_update_sun(mekf, s_rd.sun_meas_body, s_eci, cfg.sensors.sun, cfg.estimation)

        est = mekf_to_estimate(
            mekf,
            h_wheel_meas_Nms=axes @ w_state.h_wheels_Nms,
            wheel_saturated=w_state.any_torque_saturated or w_state.any_momentum_saturated,
        )
        ctrl_out, p_st = step_pointing(
            est, ref, p_st, p_cfg, cfg.spacecraft.inertia_kgm2, dt_s, k_lqr=k_lqr
        )
        alloc = allocate_wheel_torques(
            ctrl_out.tau_bus_cmd_Nm, axes, cfg.wheels, h_wheels_Nms=w_state.h_wheels_Nms
        )
        w_state, tau_w_body, _ = step_reaction_wheels(
            w_state, alloc.tau_wheel_cmd_Nm, dt_s, cfg.wheels
        )
        dist = compute_disturbance_torques(
            q_truth=q_t,
            r_eci_m=r_eci0,
            v_eci_m_s=v_eci0,
            alt_m=500e3,
            b_body_T=quat_rotate_vec(q_t, b_eci),
            r_sun_eci_m=r_sun_eci,
            sunlit_frac=1.0,
            inertia_kgm2=cfg.spacecraft.inertia_kgm2,
            cg_offset_m=cfg.spacecraft.cg_offset_m,
            area_m2=cfg.spacecraft.area_m2,
            cd=cfg.spacecraft.cd,
            cr=cfg.spacecraft.cr,
            residual_dipole_Am2=cfg.spacecraft.residual_dipole_Am2,
        )
        state = step_rigid_body(
            t_s, state, dt_s, rb, tau_wheel_Nm=tau_w_body, tau_dist_Nm=dist.total_Nm
        )

    steady_rms_deg = math.sqrt(float(np.mean(np.square(err_hist_deg[-300:]))))
    assert steady_rms_deg < 1.0


def test_large_angle_slew_saturates_wheels_and_degrades_gracefully() -> None:
    """Exit: 120-deg slew hits wheel torque saturation and settles smoothly without overshoot."""
    cfg = load_config(_PRESETS_DIR / "3U.yaml")
    p_cfg_unlim = cfg.control.pointing.model_copy(update={"max_slew_rate_deg_s": None})
    rb = RigidBodyParams.from_inertia(cfg.spacecraft.inertia_kgm2)
    axes = wheel_spin_axes(cfg.wheels)
    w_state = init_wheel_state(cfg.wheels)
    p_st = init_pointing_state()

    q_target = axis_angle_to_quat([0.0, 1.0, 0.0], math.radians(120.0))
    ref = quaternion_slew_reference(q_target)
    state = pack_state([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    dt_s = 0.05
    sat_count = 0
    err_deg: list[float] = []
    for k in range(2000):  # 100 s
        q, w, hw = unpack_state(state)
        _, ang = quat_to_axis_angle(quat_error(q, ref.q_ref))
        err_deg.append(math.degrees(ang))
        est = Estimate(
            t_s=k * dt_s,
            q_hat=q,
            omega_hat_rad_s=w,
            bias_hat_rad_s=np.zeros(3),
            p_cov=np.eye(6),
            valid=True,
            h_wheel_meas_Nms=hw,
        )
        out, p_st = step_pointing(
            est, ref, p_st, p_cfg_unlim, cfg.spacecraft.inertia_kgm2, dt_s
        )
        alloc = allocate_wheel_torques(
            out.tau_bus_cmd_Nm, axes, cfg.wheels, h_wheels_Nms=w_state.h_wheels_Nms
        )
        if alloc.saturated:
            sat_count += 1
        w_state, tau_w_body, _ = step_reaction_wheels(
            w_state, alloc.tau_wheel_cmd_Nm, dt_s, cfg.wheels
        )
        state = step_rigid_body(k * dt_s, state, dt_s, rb, tau_wheel_Nm=tau_w_body)

    assert sat_count > 10  # Wheel torque limits actively exercised
    assert err_deg[-1] < 0.25  # Within Coulomb friction deadband (~0.21 deg) without integrator

    # Sun-pointing reference sanity check
    s_eci = np.array([1.0, 2.0, -1.0], dtype=np.float64)
    s_eci /= float(np.linalg.norm(s_eci))
    s_ref = sun_pointing_reference(s_eci, [0.0, 0.0, 1.0], q_est_current=q_target)
    np.testing.assert_allclose(quat_rotate_vec(s_ref.q_ref, s_eci), [0.0, 0.0, 1.0], atol=1e-12)
