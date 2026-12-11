"""Multi-rate closed-loop ADCS simulation engine and fault-injection API.

Loop architecture:
    Truth -> Sensors -> Estimator -> ModeManager -> Controller -> Allocation -> Actuators -> Plant
                            |                                                              |
                            +---------------------> Telemetry Logger <---------------------+

Rule 2 compliance: controllers and ModeManager consume ONLY Estimate and HealthFlags.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
from numpy.typing import NDArray

from adcs_sim.actuators.allocation import allocate_wheel_torques
from adcs_sim.actuators.magnetorquer import command_magnetorquer, mtq_is_active
from adcs_sim.actuators.reaction_wheel import (
    init_wheel_state,
    step_reaction_wheels,
    wheel_spin_axes,
)
from adcs_sim.config.schema import AdcsConfig
from adcs_sim.control.bdot import auto_bdot_gain_am2_s_t, init_bdot_state, step_bdot
from adcs_sim.control.lqr import compute_lqr_gain, step_pointing
from adcs_sim.control.mode_manager import (
    AdcsMode,
    HealthFlags,
    ModeManagerState,
    ModeTransition,
    init_mode_manager,
    step_mode_manager,
)
from adcs_sim.control.momentum_dump import init_momentum_dump_state, step_momentum_dump
from adcs_sim.control.pd_pointing import init_pointing_state
from adcs_sim.control.references import (
    nadir_pointing_reference,
    sun_pointing_reference,
)
from adcs_sim.core.frames import dcm_ecef_to_eci
from adcs_sim.core.quaternion import (
    quat_error,
    quat_normalize,
    quat_rotate_vec,
    quat_to_axis_angle,
)
from adcs_sim.core.time import datetime_to_jd
from adcs_sim.core.types import FdirTelemetry, MekfUpdateHistory
from adcs_sim.dynamics.disturbances import compute_disturbance_torques
from adcs_sim.environment.eclipse import illumination_fraction
from adcs_sim.environment.magfield import igrf_ecef_batch_t, tilted_dipole_ecef_t
from adcs_sim.environment.orbit import (
    OrbitalConstants,
    keplerian_period_s,
    propagate_orbit_trajectory,
)
from adcs_sim.environment.sun import sun_position_eci
from adcs_sim.estimation.mekf import (
    MekfState,
    MekfUpdateLog,
    init_mekf_state,
    mekf_propagate,
    mekf_to_estimate,
    mekf_update_mag,
    mekf_update_sun,
)
from adcs_sim.estimation.quest import quest_attitude
from adcs_sim.estimation.triad import triad_attitude
from adcs_sim.sensors.gyro import init_gyro_state, sample_gyro
from adcs_sim.sensors.magnetometer import init_mag_state, sample_magnetometer
from adcs_sim.sensors.sunsensor import init_sun_state, sample_sun_sensor

FloatArray = NDArray[np.float64]

_ENV_GRID_DT_S: float = 5.0
_TWO_PI: float = 2.0 * math.pi
_MODE_TO_ID: dict[AdcsMode, int] = {
    AdcsMode.DETUMBLE: 0,
    AdcsMode.SUN_ACQUIRE: 1,
    AdcsMode.NADIR_POINT: 2,
    AdcsMode.SAFE: 3,
}


@dataclass(frozen=True)
class FaultSchedule:
    """Deterministic time-windowed fault injection schedule."""

    gyro_dropout_windows: tuple[tuple[float, float], ...] = ()
    gyro_bias_jumps: tuple[tuple[float, tuple[float, float, float]], ...] = ()
    mag_dropout_windows: tuple[tuple[float, float], ...] = ()
    sun_stuck_windows: tuple[tuple[float, float, tuple[float, float, float]], ...] = ()
    wheel_failure_events: tuple[tuple[float, int], ...] = ()
    battery_low_windows: tuple[tuple[float, float], ...] = ()
    secular_disturbance_Nm: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class SimResult:
    """Logged telemetry and metadata from a closed-loop ADCS simulation."""

    times_s: FloatArray
    orbit_period_s: float
    q_true: FloatArray
    q_hat: FloatArray
    omega_true_rad_s: FloatArray
    omega_hat_rad_s: FloatArray
    h_wheels_Nms: FloatArray
    tau_wheel_Nm: FloatArray
    dipole_cmd_Am2: FloatArray
    modes: tuple[AdcsMode, ...]
    pointing_err_deg: FloatArray
    est_err_deg: FloatArray
    cov_trace_rad2: FloatArray
    sunlit_frac: FloatArray
    r_eci_m: FloatArray
    v_eci_m_s: FloatArray
    sun_unit_eci: FloatArray
    transitions: tuple[ModeTransition, ...]
    fdir: FdirTelemetry | None = None


def _in_windows(t_s: float, windows: tuple[tuple[float, float], ...]) -> bool:
    return any(t0 <= t_s < t1 for t0, t1 in windows)


def _fast_rk4_rigid_body_step(
    q: FloatArray,
    w: FloatArray,
    hw: FloatArray,
    j_mat: FloatArray,
    j_inv: FloatArray,
    tau_w: FloatArray,
    tau_ext: FloatArray,
    dt_s: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Advance [q(4), omega(3), h_w(3)] one RK4 step with exact rigid-body + wheel equations."""
    ext_minus_tw = tau_ext - tau_w

    def _deriv(
        qv: FloatArray, wv: FloatArray, hv: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        qw, qx, qy, qz = float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3])
        wx, wy, wz = float(wv[0]), float(wv[1]), float(wv[2])
        q_dot = 0.5 * np.array(
            [
                -qx * wx - qy * wy - qz * wz,
                qw * wx + qy * wz - qz * wy,
                qw * wy - qx * wz + qz * wx,
                qw * wz + qx * wy - qy * wx,
            ],
            dtype=np.float64,
        )
        hx, hy, hz = j_mat @ wv + hv
        w_dot = j_inv @ np.array(
            [
                -(wy * hz - wz * hy) + ext_minus_tw[0],
                -(wz * hx - wx * hz) + ext_minus_tw[1],
                -(wx * hy - wy * hx) + ext_minus_tw[2],
            ],
            dtype=np.float64,
        )
        return q_dot, w_dot, tau_w

    h2 = 0.5 * dt_s
    kq1, kw1, kh1 = _deriv(q, w, hw)
    kq2, kw2, kh2 = _deriv(q + h2 * kq1, w + h2 * kw1, hw + h2 * kh1)
    kq3, kw3, kh3 = _deriv(q + h2 * kq2, w + h2 * kw2, hw + h2 * kh2)
    kq4, kw4, kh4 = _deriv(q + dt_s * kq3, w + dt_s * kw3, hw + dt_s * kh3)

    h6 = dt_s / 6.0
    q_next = quat_normalize(q + h6 * (kq1 + 2.0 * kq2 + 2.0 * kq3 + kq4))
    w_next = w + h6 * (kw1 + 2.0 * kw2 + 2.0 * kw3 + kw4)
    hw_next = hw + h6 * (kh1 + 2.0 * kh2 + 2.0 * kh3 + kh4)
    return q_next, w_next, hw_next


def _precompute_environment(
    cfg: AdcsConfig, t_end_s: float
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """Precompute orbit, B_ECI, Sun ECI, and eclipse fraction on a coarse 5 s grid."""
    env_times = np.arange(0.0, t_end_s + _ENV_GRID_DT_S, _ENV_GRID_DT_S, dtype=np.float64)
    traj = propagate_orbit_trajectory(
        cfg.orbit,
        cfg.sim.epoch_utc,
        env_times,
        prop_mode=cfg.environment.orbit_propagator,
    )
    r_grid = np.asarray([s.r_eci_m for s in traj], dtype=np.float64)
    v_grid = np.asarray([s.v_eci_m_s for s in traj], dtype=np.float64)
    alt_grid = np.asarray([s.alt_m for s in traj], dtype=np.float64)

    if cfg.environment.mag_model == "igrf":
        lats = np.asarray([s.lat_rad for s in traj], dtype=np.float64)
        lons = np.asarray([s.lon_rad for s in traj], dtype=np.float64)
        b_ecef_grid = igrf_ecef_batch_t(lats, lons, alt_grid, cfg.sim.epoch_utc)
        b_eci_grid = np.asarray(
            [dcm_ecef_to_eci(s.jd_utc) @ b_ecef_grid[i] for i, s in enumerate(traj)],
            dtype=np.float64,
        )
    else:
        b_eci_grid = np.asarray(
            [
                dcm_ecef_to_eci(s.jd_utc) @ tilted_dipole_ecef_t(s.r_ecef_m)
                for s in traj
            ],
            dtype=np.float64,
        )

    r_sun_grid = np.empty((len(traj), 3), dtype=np.float64)
    s_unit_grid = np.empty((len(traj), 3), dtype=np.float64)
    nu_grid = np.empty(len(traj), dtype=np.float64)
    for i, s in enumerate(traj):
        sun_st = sun_position_eci(s.jd_utc)
        r_sun_grid[i] = sun_st.r_sun_eci_m
        s_unit_grid[i] = sun_st.sun_unit_eci
        nu_grid[i] = illumination_fraction(
            cfg.environment.eclipse_model,
            s.r_eci_m,
            sun_st.r_sun_eci_m,
            sun_st.sun_unit_eci,
        )
    return env_times, r_grid, v_grid, alt_grid, b_eci_grid, r_sun_grid, s_unit_grid, nu_grid


def run_simulation(
    cfg: AdcsConfig,
    *,
    faults: FaultSchedule | None = None,
    initial_mode: AdcsMode = AdcsMode.DETUMBLE,
    bootstrap_with_vectors: bool = True,
    record_updates: bool = True,
) -> SimResult:
    """Execute a full deterministic multi-rate closed-loop ADCS simulation."""
    fault_sched = FaultSchedule() if faults is None else faults
    rng = np.random.default_rng(cfg.sim.seed)

    orbit_period_s = keplerian_period_s(cfg.orbit)
    t_end_s = cfg.sim.duration_orbits * orbit_period_s
    dt_s = cfg.sim.dt_s
    n_steps = max(1, round(t_end_s / dt_s))

    env_times, r_grid, v_grid, alt_grid, b_eci_grid, r_sun_grid, s_unit_grid, nu_grid = (
        _precompute_environment(cfg, t_end_s)
    )

    # Plant state initialization
    j_mat = np.asarray(cfg.spacecraft.inertia_kgm2, dtype=np.float64)
    j_inv = np.linalg.inv(j_mat)
    axes = wheel_spin_axes(cfg.wheels)
    w_cluster = init_wheel_state(cfg.wheels, cfg.initial.wheel_momentum_Nms)
    q_true = quat_normalize(cfg.initial.q)
    w_true = np.radians(np.asarray(cfg.initial.omega_deg_s, dtype=np.float64))
    hw_body = np.asarray(axes @ w_cluster.h_wheels_Nms, dtype=np.float64)

    # Sensor states
    g_state = init_gyro_state(cfg.sensors.gyro)
    m_state = init_mag_state()
    s_state = init_sun_state()

    # Estimator state (initialized blindly at identity unless vectors bootstrap it)
    mekf: MekfState = init_mekf_state(cfg.estimation, q0_init=np.array([1.0, 0.0, 0.0, 0.0]))
    vector_bootstrapped = False
    nis_reject_streak = 0
    sun_nis_reject_streak = 0
    mag_stride = max(1, round((1.0 / cfg.sensors.mag.rate_hz) / dt_s))
    sun_stride = max(1, round((1.0 / cfg.sensors.sun.rate_hz) / dt_s))

    # FSW controller states
    if cfg.control.detumble.k_bdot_Am2_s_T is not None:
        k_bdot = cfg.control.detumble.k_bdot_Am2_s_T
    elif cfg.orbit.keplerian is not None:
        a_m = OrbitalConstants.re_earth_m + cfg.orbit.keplerian.alt_km * 1000.0
        k_bdot = auto_bdot_gain_am2_s_t(
            orbit_period_s, math.radians(cfg.orbit.keplerian.inc_deg), j_mat, a_m
        )
    else:
        a_m = (
            OrbitalConstants.mu_earth_m3_s2 * (orbit_period_s / _TWO_PI) ** 2
        ) ** (1.0 / 3.0)
        h_orb = np.cross(r_grid[0], v_grid[0])
        inc_rad = math.acos(max(-1.0, min(1.0, float(h_orb[2] / np.linalg.norm(h_orb)))))
        k_bdot = auto_bdot_gain_am2_s_t(orbit_period_s, inc_rad, j_mat, a_m)

    bdot_state = init_bdot_state()
    pointing_state = init_pointing_state()
    dump_state = init_momentum_dump_state()
    mode_state: ModeManagerState = init_mode_manager(initial_mode)
    k_lqr = (
        compute_lqr_gain(j_mat, cfg.control.pointing)
        if cfg.control.pointing.mode == "lqr"
        else None
    )

    ctrl_dt_s = 1.0 / cfg.control.rate_hz
    ctrl_stride = max(1, round(ctrl_dt_s / dt_s))
    log_dt = cfg.sim.log_dt_s if cfg.sim.log_dt_s is not None else ctrl_dt_s
    log_stride = max(1, round(log_dt / dt_s))
    n_logs = (n_steps + log_stride - 1) // log_stride

    # Preallocated output arrays
    times_out = np.empty(n_logs, dtype=np.float64)
    q_true_out = np.empty((n_logs, 4), dtype=np.float64)
    q_hat_out = np.empty((n_logs, 4), dtype=np.float64)
    w_true_out = np.empty((n_logs, 3), dtype=np.float64)
    w_hat_out = np.empty((n_logs, 3), dtype=np.float64)
    hw_out = np.empty((n_logs, cfg.wheels.num_wheels), dtype=np.float64)
    tau_w_out = np.empty((n_logs, 3), dtype=np.float64)
    dipole_out = np.empty((n_logs, 3), dtype=np.float64)
    modes_out: list[AdcsMode] = []
    pt_err_out = np.empty(n_logs, dtype=np.float64)
    est_err_out = np.empty(n_logs, dtype=np.float64)
    cov_tr_out = np.empty(n_logs, dtype=np.float64)
    nu_out = np.empty(n_logs, dtype=np.float64)
    r_eci_out = np.empty((n_logs, 3), dtype=np.float64)
    v_eci_out = np.empty((n_logs, 3), dtype=np.float64)
    s_unit_out = np.empty((n_logs, 3), dtype=np.float64)

    # Preallocated truth-free FDIR telemetry arrays
    f_mag_innov = np.zeros((n_logs, 3), dtype=np.float64)
    f_mag_s = np.zeros((n_logs, 3, 3), dtype=np.float64)
    f_mag_norm = np.zeros((n_logs, 3), dtype=np.float64)
    f_mag_nis = np.zeros(n_logs, dtype=np.float64)
    f_mag_upd = np.zeros(n_logs, dtype=np.bool_)
    f_mag_acc = np.zeros(n_logs, dtype=np.bool_)
    f_mag_blk = np.zeros(n_logs, dtype=np.bool_)

    f_sun_innov = np.zeros((n_logs, 3), dtype=np.float64)
    f_sun_s = np.zeros((n_logs, 3, 3), dtype=np.float64)
    f_sun_norm = np.zeros((n_logs, 3), dtype=np.float64)
    f_sun_nis = np.zeros(n_logs, dtype=np.float64)
    f_sun_upd = np.zeros(n_logs, dtype=np.bool_)
    f_sun_acc = np.zeros(n_logs, dtype=np.bool_)

    f_bias_hat = np.zeros((n_logs, 3), dtype=np.float64)
    f_dbias_dt = np.zeros((n_logs, 3), dtype=np.float64)
    f_cov_tot = np.zeros(n_logs, dtype=np.float64)
    f_cov_att = np.zeros(n_logs, dtype=np.float64)
    f_cov_bias = np.zeros(n_logs, dtype=np.float64)
    f_att_corr = np.zeros(n_logs, dtype=np.float64)
    f_est_valid = np.zeros(n_logs, dtype=np.bool_)
    f_eclipse = np.zeros(n_logs, dtype=np.bool_)
    f_torquer = np.zeros(n_logs, dtype=np.bool_)
    f_mode_ids = np.zeros(n_logs, dtype=np.uint8)
    f_omega_norm = np.zeros(n_logs, dtype=np.float64)
    f_gyro_valid = np.zeros(n_logs, dtype=np.bool_)
    f_mag_valid = np.zeros(n_logs, dtype=np.bool_)
    f_sun_valid = np.zeros(n_logs, dtype=np.bool_)

    upd_times: list[float] = []
    upd_sids: list[int] = []
    upd_innov: list[FloatArray] = []
    upd_s_mat: list[FloatArray] = []
    upd_norm: list[FloatArray] = []
    upd_nis: list[float] = []
    upd_dof: list[int] = []
    upd_acc: list[bool] = []
    upd_corr: list[float] = []

    pending_mag_log: MekfUpdateLog | None = None
    pending_sun_log: MekfUpdateLog | None = None
    pending_att_corr_rad = 0.0
    prev_logged_bias = mekf.bias_hat_rad_s.copy()
    prev_logged_t_s = 0.0

    active_wheels = np.ones(cfg.wheels.num_wheels, dtype=np.bool_)
    fired_wheel_faults: set[int] = set()
    fired_bias_jumps: set[int] = set()

    # Zero-order hold actuator commands
    tau_wheel_cmd_vec = np.zeros(cfg.wheels.num_wheels, dtype=np.float64)
    m_cmd = np.zeros(3, dtype=np.float64)
    gyro_bad_timer_s = 0.0
    last_tau_cmd = np.zeros(3, dtype=np.float64)
    last_tau_ach = np.zeros(3, dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)
    secular_vec = (
        np.asarray(fault_sched.secular_disturbance_Nm, dtype=np.float64)
        if fault_sched.secular_disturbance_Nm is not None
        else zero3
    )

    _ = (datetime_to_jd, timedelta)

    log_idx = 0
    for step in range(n_steps):
        t_s = step * dt_s

        # 1. Interpolate orbital environment
        idx_f = min(t_s / _ENV_GRID_DT_S, float(len(env_times) - 1) - 1e-9)
        i0 = int(idx_f)
        frac = idx_f - i0
        r_eci = (1.0 - frac) * r_grid[i0] + frac * r_grid[i0 + 1]
        v_eci = (1.0 - frac) * v_grid[i0] + frac * v_grid[i0 + 1]
        alt_m = float((1.0 - frac) * alt_grid[i0] + frac * alt_grid[i0 + 1])
        b_eci = (1.0 - frac) * b_eci_grid[i0] + frac * b_eci_grid[i0 + 1]
        r_sun_eci = (1.0 - frac) * r_sun_grid[i0] + frac * r_sun_grid[i0 + 1]
        s_unit_eci = (1.0 - frac) * s_unit_grid[i0] + frac * s_unit_grid[i0 + 1]
        s_unit_eci = s_unit_eci / float(np.linalg.norm(s_unit_eci))
        nu = float(nu_grid[i0])

        b_true_body = quat_rotate_vec(q_true, b_eci)
        s_true_body = quat_rotate_vec(q_true, s_unit_eci)

        # 2. Check fault injections
        for j_idx, (t_jump, db_vec) in enumerate(fault_sched.gyro_bias_jumps):
            if j_idx not in fired_bias_jumps and t_s >= t_jump:
                bias_jump = np.asarray(db_vec, dtype=np.float64)
                fired_bias_jumps.add(j_idx)
                break
        else:
            bias_jump = None

        for w_idx_ev, (t_fail, wheel_id) in enumerate(fault_sched.wheel_failure_events):
            if w_idx_ev not in fired_wheel_faults and t_s >= t_fail:
                if 0 <= wheel_id < cfg.wheels.num_wheels:
                    active_wheels[wheel_id] = False
                fired_wheel_faults.add(w_idx_ev)

        gyro_drop = _in_windows(t_s, fault_sched.gyro_dropout_windows)
        mag_drop = _in_windows(t_s, fault_sched.mag_dropout_windows)
        batt_low = _in_windows(t_s, fault_sched.battery_low_windows)

        stuck_sun_vec: tuple[float, float, float] | None = None
        for t0_s, t1_s, s_vec in fault_sched.sun_stuck_windows:
            if t0_s <= t_s < t1_s:
                stuck_sun_vec = s_vec
                break

        # 3. Sample sensors (MTQ blanking applies when MTQ actively firing)
        mtq_firing_desired = mode_state.mode in (AdcsMode.DETUMBLE, AdcsMode.SAFE) or (
            dump_state.dump_active
        )
        mtq_window_active = mtq_firing_desired and mtq_is_active(t_s, cfg.magnetorquers)

        g_rd, g_state = sample_gyro(
            t_s,
            w_true,
            cfg.sensors.gyro,
            g_state,
            rng,
            fault_dropout=gyro_drop,
            fault_bias_jump_rad_s=bias_jump,
        )
        m_rd, m_state = sample_magnetometer(
            t_s,
            b_true_body,
            cfg.sensors.mag,
            m_state,
            rng,
            mtq_active=mtq_window_active,
            fault_dropout=mag_drop,
        )
        s_rd, s_state = sample_sun_sensor(
            t_s,
            s_true_body,
            nu,
            cfg.sensors.sun,
            s_state,
            rng,
            fault_stuck_vec=stuck_sun_vec,
        )

        # 4. Estimator update (never sees truth!)
        gyro_bad_timer_s = 0.0 if g_rd.valid else gyro_bad_timer_s + dt_s
        if g_rd.valid:
            mekf = mekf_propagate(mekf, g_rd.omega_meas_rad_s, dt_s, cfg.sensors.gyro)
        else:
            # Propagate covariance without rate measurement during gyro dropout
            mekf = mekf_propagate(
                mekf, mekf.omega_hat_rad_s + mekf.bias_hat_rad_s, dt_s, cfg.sensors.gyro
            )

        # Coarse initial vector bootstrap via QUEST/TRIAD (once on boot)
        if bootstrap_with_vectors and not vector_bootstrapped and m_rd.valid and s_rd.valid:
            if cfg.estimation.method == "triad":
                t_init = triad_attitude(
                    s_rd.sun_meas_body,
                    m_rd.b_meas_body_T,
                    s_unit_eci,
                    b_eci,
                    min_collinearity_deg=cfg.estimation.min_collinearity_deg,
                )
                q_boot, ok_boot = t_init.q_bi, t_init.valid
            else:
                q_init = quest_attitude(
                    [s_rd.sun_meas_body, m_rd.b_meas_body_T],
                    [s_unit_eci, b_eci],
                    [cfg.estimation.sun_weight, cfg.estimation.mag_weight],
                )
                q_boot, ok_boot = q_init.q_bi, q_init.valid
            if ok_boot:
                mekf = init_mekf_state(
                    cfg.estimation, q0_init=q_boot, bias0_rad_s=mekf.bias_hat_rad_s, t0_s=t_s
                )
                vector_bootstrapped = True
                nis_reject_streak = 0
                sun_nis_reject_streak = 0

        if m_rd.valid and (step % mag_stride == 0):
            mekf = mekf_update_mag(mekf, m_rd.b_meas_body_T, b_eci, cfg.sensors.mag, cfg.estimation)
            if mekf.last_mag_update is not None:
                pending_mag_log = mekf.last_mag_update
                pending_att_corr_rad += mekf.last_mag_update.att_corr_rad
                if record_updates:
                    upd_times.append(t_s)
                    upd_sids.append(0)
                    upd_innov.append(mekf.last_mag_update.innov)
                    upd_s_mat.append(mekf.last_mag_update.s_mat)
                    upd_norm.append(mekf.last_mag_update.norm_innov)
                    upd_nis.append(mekf.last_mag_update.nis)
                    upd_dof.append(mekf.last_mag_update.dof)
                    upd_acc.append(mekf.last_mag_update.accepted)
                    upd_corr.append(mekf.last_mag_update.att_corr_rad)
        if s_rd.valid and (step % sun_stride == 0):
            prev_sun_upd = mekf.last_sun_update
            mekf = mekf_update_sun(
                mekf, s_rd.sun_meas_body, s_unit_eci, cfg.sensors.sun, cfg.estimation
            )
            if mekf.last_sun_update is not None and mekf.last_sun_update is not prev_sun_upd:
                pending_sun_log = mekf.last_sun_update
                pending_att_corr_rad += mekf.last_sun_update.att_corr_rad
                if record_updates:
                    upd_times.append(t_s)
                    upd_sids.append(1)
                    upd_innov.append(mekf.last_sun_update.innov)
                    upd_s_mat.append(mekf.last_sun_update.s_mat)
                    upd_norm.append(mekf.last_sun_update.norm_innov)
                    upd_nis.append(mekf.last_sun_update.nis)
                    upd_dof.append(mekf.last_sun_update.dof)
                    upd_acc.append(mekf.last_sun_update.accepted)
                    upd_corr.append(mekf.last_sun_update.att_corr_rad)
            if not mekf.sun_accepted:
                sun_nis_reject_streak += 1
            else:
                sun_nis_reject_streak = 0
        elif not s_rd.valid:
            sun_nis_reject_streak = 0

        if (m_rd.valid and not mekf.mag_accepted) or (s_rd.valid and not mekf.sun_accepted):
            nis_reject_streak += 1
        elif (m_rd.valid and mekf.mag_accepted) or (s_rd.valid and mekf.sun_accepted):
            nis_reject_streak = 0

        if cfg.estimation.method in ("triad", "quest") and m_rd.valid and s_rd.valid:
            if cfg.estimation.method == "triad":
                snap = triad_attitude(
                    s_rd.sun_meas_body,
                    m_rd.b_meas_body_T,
                    s_unit_eci,
                    b_eci,
                    min_collinearity_deg=cfg.estimation.min_collinearity_deg,
                )
                q_snap, valid_snap = snap.q_bi, snap.valid
            else:
                q_res = quest_attitude(
                    [s_rd.sun_meas_body, m_rd.b_meas_body_T],
                    [s_unit_eci, b_eci],
                    [cfg.estimation.sun_weight, cfg.estimation.mag_weight],
                )
                q_snap, valid_snap = q_res.q_bi, q_res.valid
            if valid_snap:
                mekf = replace(mekf, q_hat=q_snap, valid=True)

        est_valid = (
            mekf.valid
            and vector_bootstrapped
            and gyro_bad_timer_s < 1.0
            and nis_reject_streak < 5
        )
        # During initial detumble before sun+mag bootstrap, gyro rate is still valid
        if mode_state.mode in (AdcsMode.DETUMBLE, AdcsMode.SAFE) and g_rd.valid:
            est_valid = est_valid or mode_state.mode == AdcsMode.DETUMBLE

        est = mekf_to_estimate(
            replace(
                mekf,
                t_s=t_s,
                omega_hat_rad_s=(
                    g_rd.omega_meas_rad_s - mekf.bias_hat_rad_s
                    if g_rd.valid
                    else mekf.omega_hat_rad_s
                ),
                valid=est_valid,
            ),
            b_meas_body_T=m_rd.b_meas_body_T if m_rd.valid else None,
            sun_meas_body=s_rd.sun_meas_body if s_rd.valid else None,
            sun_valid=s_rd.valid,
            h_wheel_meas_Nms=np.asarray(axes @ w_cluster.h_wheels_Nms, dtype=np.float64),
            wheel_saturated=w_cluster.any_torque_saturated or w_cluster.any_momentum_saturated,
        )

        # 5. Controller & ModeManager tick (ZOH between controller ticks)
        do_ctrl = step % ctrl_stride == 0
        do_log = (step % log_stride == 0) and (log_idx < n_logs)

        if do_ctrl or do_log:
            sun_ref_curr = sun_pointing_reference(
                s_unit_eci, cfg.control.pointing.sun_boresight_body, q_est_current=est.q_hat
            )
            nadir_ref_curr = nadir_pointing_reference(
                r_eci,
                v_eci,
                cfg.control.pointing.nadir_axis_body,
                cfg.control.pointing.ram_axis_body,
            )

        if do_ctrl:
            sun_err_deg: float | None = None
            if est.sun_valid and est.sun_meas_body is not None:
                cos_s = max(
                    -1.0,
                    min(
                        1.0,
                        float(
                            np.dot(
                                est.sun_meas_body,
                                np.asarray(
                                    cfg.control.pointing.sun_boresight_body, dtype=np.float64
                                ),
                            )
                        ),
                    ),
                )
                sun_err_deg = math.degrees(math.acos(cos_s))

            active_axes = axes[:, active_wheels]
            has_3axis_wheels = (
                int(np.sum(np.linalg.svd(active_axes, compute_uv=False) > 1e-8)) == 3
                if active_axes.shape[1] >= 3
                else False
            )
            health = HealthFlags(
                battery_low=batt_low,
                gyro_fault=gyro_bad_timer_s >= 1.5,
                mag_fault=False,
                sun_fault=sun_nis_reject_streak >= 5,
                wheel_fault=not has_3axis_wheels,
            )

            mode_state = step_mode_manager(
                est, health, mode_state, cfg.modes, ctrl_dt_s, sun_err_deg=sun_err_deg
            )

            if mode_state.mode in (AdcsMode.DETUMBLE, AdcsMode.SAFE):
                b_out, bdot_state = step_bdot(
                    est, bdot_state, cfg.control.detumble, cfg.magnetorquers, k_bdot
                )
                omega_est_deg = math.degrees(float(np.linalg.norm(est.omega_hat_rad_s)))
                if (
                    mode_state.mode == AdcsMode.SAFE
                    and omega_est_deg <= cfg.modes.detumble_exit_deg_s
                ):
                    m_cmd = zero3
                else:
                    m_cmd = b_out.dipole_cmd_Am2
                # Spin down wheels cleanly toward zero during detumble/safe
                tau_wheel_cmd_vec = -0.1 * w_cluster.h_wheels_Nms
                tau_wheel_cmd_vec = np.clip(
                    tau_wheel_cmd_vec, -cfg.wheels.max_torque_Nm, cfg.wheels.max_torque_Nm
                )
                dump_state = init_momentum_dump_state()
            else:
                ref = sun_ref_curr if mode_state.mode == AdcsMode.SUN_ACQUIRE else nadir_ref_curr
                p_out, pointing_state = step_pointing(
                    est,
                    ref,
                    pointing_state,
                    cfg.control.pointing,
                    j_mat,
                    ctrl_dt_s,
                    k_lqr=k_lqr,
                    last_tau_achieved_Nm=last_tau_ach,
                    last_tau_cmd_Nm=last_tau_cmd,
                )
                alloc = allocate_wheel_torques(
                    p_out.tau_bus_cmd_Nm,
                    axes,
                    cfg.wheels,
                    h_wheels_Nms=w_cluster.h_wheels_Nms,
                    active_mask=active_wheels,
                )
                tau_wheel_cmd_vec = alloc.tau_wheel_cmd_Nm
                last_tau_cmd = p_out.tau_bus_cmd_Nm
                last_tau_ach = alloc.achieved_bus_torque_Nm

                d_out, dump_state = step_momentum_dump(
                    est,
                    dump_state,
                    cfg.control.dump,
                    cfg.magnetorquers,
                    cfg.wheels.max_momentum_Nms,
                    direction_preserving_sat=cfg.control.detumble.direction_preserving_sat,
                    h_wheels_meas_Nms=w_cluster.h_wheels_Nms,
                )
                m_cmd = d_out.dipole_cmd_Am2

        # 6. Actuators & truth plant step
        w_cluster, tau_wheel_body, _ = step_reaction_wheels(
            w_cluster, tau_wheel_cmd_vec, dt_s, cfg.wheels, active_mask=active_wheels
        )
        enforce_mtq = (
            mode_state.mode in (AdcsMode.DETUMBLE, AdcsMode.SAFE) or dump_state.dump_active
        )
        mtq_out = command_magnetorquer(
            t_s,
            m_cmd,
            b_true_body,
            cfg.magnetorquers,
            direction_preserving=cfg.control.detumble.direction_preserving_sat,
            enforce_duty_window=enforce_mtq,
        )

        dist = compute_disturbance_torques(
            q_truth=q_true,
            r_eci_m=r_eci,
            v_eci_m_s=v_eci,
            alt_m=alt_m,
            b_body_T=b_true_body,
            r_sun_eci_m=r_sun_eci,
            sunlit_frac=nu,
            inertia_kgm2=j_mat,
            cg_offset_m=cfg.spacecraft.cg_offset_m,
            area_m2=cfg.spacecraft.area_m2,
            cd=cfg.spacecraft.cd,
            cr=cfg.spacecraft.cr,
            residual_dipole_Am2=cfg.spacecraft.residual_dipole_Am2,
            atmo_model=cfg.environment.atmosphere_model,
            f107_sfu=cfg.environment.f107_sfu,
            ap_index=cfg.environment.ap_index,
            enable_gravity_gradient=cfg.environment.enable_gravity_gradient,
            enable_aero=cfg.environment.enable_aero,
            enable_srp=cfg.environment.enable_srp,
            enable_residual_dipole=cfg.environment.enable_residual_dipole,
        )
        tau_ext = dist.total_Nm + mtq_out.torque_body_Nm + secular_vec

        # 7. Log telemetry before advancing plant
        if do_log:
            active_ref = (
                sun_ref_curr if mode_state.mode == AdcsMode.SUN_ACQUIRE else nadir_ref_curr
            )
            _, pt_rad = quat_to_axis_angle(quat_error(q_true, active_ref.q_ref))
            _, est_rad = quat_to_axis_angle(quat_error(q_true, mekf.q_hat))

            times_out[log_idx] = t_s
            q_true_out[log_idx] = q_true
            q_hat_out[log_idx] = mekf.q_hat
            w_true_out[log_idx] = w_true
            w_hat_out[log_idx] = est.omega_hat_rad_s
            hw_out[log_idx] = w_cluster.h_wheels_Nms
            tau_w_out[log_idx] = tau_wheel_body
            dipole_out[log_idx] = mtq_out.dipole_actual_Am2
            modes_out.append(mode_state.mode)
            pt_err_out[log_idx] = math.degrees(pt_rad)
            est_err_out[log_idx] = math.degrees(est_rad)
            cov_tr_out[log_idx] = float(np.trace(mekf.p_cov[:3, :3]))
            nu_out[log_idx] = nu
            r_eci_out[log_idx] = r_eci
            v_eci_out[log_idx] = v_eci
            s_unit_out[log_idx] = s_unit_eci

            if pending_mag_log is not None:
                f_mag_innov[log_idx] = pending_mag_log.innov
                f_mag_s[log_idx] = pending_mag_log.s_mat
                f_mag_norm[log_idx] = pending_mag_log.norm_innov
                f_mag_nis[log_idx] = pending_mag_log.nis
                f_mag_upd[log_idx] = True
                f_mag_acc[log_idx] = pending_mag_log.accepted
            f_mag_blk[log_idx] = m_rd.blanked

            if pending_sun_log is not None:
                f_sun_innov[log_idx] = pending_sun_log.innov
                f_sun_s[log_idx] = pending_sun_log.s_mat
                f_sun_norm[log_idx] = pending_sun_log.norm_innov
                f_sun_nis[log_idx] = pending_sun_log.nis
                f_sun_upd[log_idx] = True
                f_sun_acc[log_idx] = pending_sun_log.accepted

            f_bias_hat[log_idx] = mekf.bias_hat_rad_s
            if log_idx > 0 and t_s > prev_logged_t_s:
                f_dbias_dt[log_idx] = (mekf.bias_hat_rad_s - prev_logged_bias) / (
                    t_s - prev_logged_t_s
                )
            prev_logged_bias = mekf.bias_hat_rad_s.copy()
            prev_logged_t_s = t_s

            tr_att = float(np.trace(mekf.p_cov[:3, :3]))
            tr_bias = float(np.trace(mekf.p_cov[3:, 3:]))
            f_cov_att[log_idx] = tr_att
            f_cov_bias[log_idx] = tr_bias
            f_cov_tot[log_idx] = tr_att + tr_bias
            f_att_corr[log_idx] = pending_att_corr_rad
            f_est_valid[log_idx] = est.valid
            f_eclipse[log_idx] = s_rd.in_eclipse
            f_torquer[log_idx] = mtq_window_active
            f_mode_ids[log_idx] = _MODE_TO_ID[mode_state.mode]
            f_omega_norm[log_idx] = float(np.linalg.norm(est.omega_hat_rad_s))
            f_gyro_valid[log_idx] = g_rd.valid
            f_mag_valid[log_idx] = m_rd.valid
            f_sun_valid[log_idx] = s_rd.valid

            pending_mag_log = None
            pending_sun_log = None
            pending_att_corr_rad = 0.0
            log_idx += 1

        q_true, w_true, hw_body = _fast_rk4_rigid_body_step(
            q_true, w_true, hw_body, j_mat, j_inv, tau_wheel_body, tau_ext, dt_s
        )

    update_history: MekfUpdateHistory | None = None
    if record_updates:
        if upd_times:
            update_history = MekfUpdateHistory(
                times_s=np.asarray(upd_times, dtype=np.float64),
                sensor_ids=np.asarray(upd_sids, dtype=np.uint8),
                innov=np.asarray(upd_innov, dtype=np.float64),
                s_mat=np.asarray(upd_s_mat, dtype=np.float64),
                norm_innov=np.asarray(upd_norm, dtype=np.float64),
                nis=np.asarray(upd_nis, dtype=np.float64),
                dof=np.asarray(upd_dof, dtype=np.uint8),
                accepted=np.asarray(upd_acc, dtype=np.bool_),
                att_corr_rad=np.asarray(upd_corr, dtype=np.float64),
            )
        else:
            update_history = MekfUpdateHistory(
                times_s=np.empty(0, dtype=np.float64),
                sensor_ids=np.empty(0, dtype=np.uint8),
                innov=np.empty((0, 3), dtype=np.float64),
                s_mat=np.empty((0, 3, 3), dtype=np.float64),
                norm_innov=np.empty((0, 3), dtype=np.float64),
                nis=np.empty(0, dtype=np.float64),
                dof=np.empty(0, dtype=np.uint8),
                accepted=np.empty(0, dtype=np.bool_),
                att_corr_rad=np.empty(0, dtype=np.float64),
            )

    fdir_telemetry = FdirTelemetry(
        times_s=times_out[:log_idx],
        mag_innov_T=f_mag_innov[:log_idx],
        mag_s_mat_T2=f_mag_s[:log_idx],
        mag_norm_innov=f_mag_norm[:log_idx],
        mag_nis=f_mag_nis[:log_idx],
        mag_updated=f_mag_upd[:log_idx],
        mag_accepted=f_mag_acc[:log_idx],
        mag_blanked=f_mag_blk[:log_idx],
        sun_innov=f_sun_innov[:log_idx],
        sun_s_mat=f_sun_s[:log_idx],
        sun_norm_innov=f_sun_norm[:log_idx],
        sun_nis=f_sun_nis[:log_idx],
        sun_updated=f_sun_upd[:log_idx],
        sun_accepted=f_sun_acc[:log_idx],
        bias_hat_rad_s=f_bias_hat[:log_idx],
        dbias_hat_dt_rad_s2=f_dbias_dt[:log_idx],
        cov_trace_total=f_cov_tot[:log_idx],
        cov_trace_att_rad2=f_cov_att[:log_idx],
        cov_trace_bias_rad2_s2=f_cov_bias[:log_idx],
        att_corr_mag_rad=f_att_corr[:log_idx],
        est_valid=f_est_valid[:log_idx],
        eclipse_flag=f_eclipse[:log_idx],
        torquer_active=f_torquer[:log_idx],
        mode_ids=f_mode_ids[:log_idx],
        omega_hat_norm_rad_s=f_omega_norm[:log_idx],
        gyro_valid=f_gyro_valid[:log_idx],
        mag_valid=f_mag_valid[:log_idx],
        sun_valid=f_sun_valid[:log_idx],
        updates=update_history,
    )

    return SimResult(
        times_s=times_out[:log_idx],
        orbit_period_s=orbit_period_s,
        q_true=q_true_out[:log_idx],
        q_hat=q_hat_out[:log_idx],
        omega_true_rad_s=w_true_out[:log_idx],
        omega_hat_rad_s=w_hat_out[:log_idx],
        h_wheels_Nms=hw_out[:log_idx],
        tau_wheel_Nm=tau_w_out[:log_idx],
        dipole_cmd_Am2=dipole_out[:log_idx],
        modes=tuple(modes_out),
        pointing_err_deg=pt_err_out[:log_idx],
        est_err_deg=est_err_out[:log_idx],
        cov_trace_rad2=cov_tr_out[:log_idx],
        sunlit_frac=nu_out[:log_idx],
        r_eci_m=r_eci_out[:log_idx],
        v_eci_m_s=v_eci_out[:log_idx],
        sun_unit_eci=s_unit_out[:log_idx],
        transitions=mode_state.transition_log,
        fdir=fdir_telemetry,
    )
