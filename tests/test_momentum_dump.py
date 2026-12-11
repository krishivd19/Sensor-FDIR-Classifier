"""Unit and 12-orbit secular-disturbance tests for Phase 7 momentum management."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adcs_sim.actuators.allocation import allocate_wheel_torques
from adcs_sim.actuators.magnetorquer import command_magnetorquer, mtq_is_active
from adcs_sim.actuators.reaction_wheel import (
    init_wheel_state,
    step_reaction_wheels,
    wheel_spin_axes,
)
from adcs_sim.analysis.plots import plot_momentum_dump
from adcs_sim.config.schema import AdcsConfig, MagnetorquersConfig, MomentumDumpConfig, load_config
from adcs_sim.control.lqr import step_pointing
from adcs_sim.control.momentum_dump import (
    init_momentum_dump_state,
    step_momentum_dump,
)
from adcs_sim.control.pd_pointing import init_pointing_state
from adcs_sim.control.references import nadir_pointing_reference
from adcs_sim.core.frames import lvlh_quat_from_rv
from adcs_sim.core.quaternion import quat_rotate_vec
from adcs_sim.core.types import Estimate
from adcs_sim.dynamics.rigid_body import RigidBodyParams, pack_state, step_rigid_body, unpack_state
from adcs_sim.environment.magfield import magfield_eci_t
from adcs_sim.environment.orbit import keplerian_period_s, propagate_orbit_trajectory
from adcs_sim.sensors.magnetometer import init_mag_state, sample_magnetometer

_PRESETS_DIR = Path(__file__).resolve().parent.parent / "adcs_sim" / "config" / "presets"


def test_momentum_dump_hysteresis_blanking_and_uncontrollable_axis() -> None:
    dump_cfg = MomentumDumpConfig(on_frac=0.75, off_frac=0.25, k_dump_1_s=0.1)
    mtq_cfg = MagnetorquersConfig(max_dipole_Am2=[0.2, 0.2, 0.2], actuate_ms=800.0, sample_ms=200.0)
    h_max = 0.02
    b_vec = np.array([2.0e-5, -1.0e-5, 1.5e-5], dtype=np.float64)

    def _est(t_s: float, h_w: np.ndarray, b_meas: np.ndarray | None) -> Estimate:
        return Estimate(
            t_s=t_s,
            q_hat=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_hat_rad_s=np.zeros(3),
            bias_hat_rad_s=np.zeros(3),
            p_cov=np.eye(6),
            valid=True,
            b_meas_body_T=b_meas,
            h_wheel_meas_Nms=h_w,
        )

    st = init_momentum_dump_state()
    # Below on_frac (0.5 < 0.75) -> inactive
    out, st = step_momentum_dump(
        _est(0.0, np.array([0.010, 0.0, 0.0]), b_vec), st, dump_cfg, mtq_cfg, h_max
    )
    assert not out.dump_active
    np.testing.assert_allclose(out.dipole_cmd_Am2, 0.0)

    # Crosses on_frac (0.80 >= 0.75) -> active, and realized torque is orthogonal to B
    out, st = step_momentum_dump(
        _est(0.8, np.array([0.016, 0.0, 0.0]), b_vec), st, dump_cfg, mtq_cfg, h_max
    )
    assert out.dump_active
    tau_mtq = np.cross(out.dipole_cmd_Am2, b_vec)
    assert float(np.dot(tau_mtq, b_vec)) == pytest.approx(0.0, abs=1e-18)

    # Purely parallel momentum error yields zero torque (uncontrollable axis)
    h_parallel = (0.018 / float(np.linalg.norm(b_vec))) * b_vec
    out_par, st = step_momentum_dump(_est(1.8, h_parallel, b_vec), st, dump_cfg, mtq_cfg, h_max)
    np.testing.assert_allclose(out_par.dipole_cmd_Am2, 0.0, atol=1e-12)

    # Between off_frac and on_frac (0.40) with blanked mag (None) -> stays active & holds B
    out_mid, st = step_momentum_dump(
        _est(2.0, np.array([0.008, 0.0, 0.0]), None), st, dump_cfg, mtq_cfg, h_max
    )
    assert out_mid.dump_active
    assert float(np.linalg.norm(out_mid.dipole_cmd_Am2)) > 0.0

    # Drops below off_frac (0.20 <= 0.25) -> turns OFF
    out_off, st = step_momentum_dump(
        _est(2.8, np.array([0.004, 0.0, 0.0]), b_vec), st, dump_cfg, mtq_cfg, h_max
    )
    assert not out_off.dump_active
    np.testing.assert_allclose(out_off.dipole_cmd_Am2, 0.0)


def _run_12orbit_secular_sim(
    cfg: AdcsConfig,
    *,
    enable_dump: bool,
    n_orbits: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run closed-loop nadir pointing under constant secular torque with dump ON/OFF."""
    orbit_period_s = keplerian_period_s(cfg.orbit)
    t_end_s = n_orbits * orbit_period_s
    dt_s = 0.5  # 2 Hz loop; use 1500 ms actuate / 500 ms sample so 0.5 s hits quiet window
    mtq_cfg = cfg.magnetorquers.model_copy(update={"actuate_ms": 1500.0, "sample_ms": 500.0})
    dump_cfg = cfg.control.dump.model_copy(
        update={"on_frac": 0.65, "off_frac": 0.25, "k_dump_1_s": 0.05}
    )
    p_cfg = cfg.control.pointing.model_copy(
        update={"wn_rad_s": 0.20, "zeta": 0.707, "max_slew_rate_deg_s": None}
    )

    # Precompute 1 orbit of ECI state & B-field? Use full 12 orbits on a 30 s grid for J2+GMST
    env_dt = 30.0
    env_times = np.arange(0.0, t_end_s + env_dt, env_dt)
    traj = propagate_orbit_trajectory(cfg.orbit, cfg.sim.epoch_utc, env_times)
    r_grid = np.asarray([s.r_eci_m for s in traj], dtype=np.float64)
    v_grid = np.asarray([s.v_eci_m_s for s in traj], dtype=np.float64)
    b_grid = np.asarray(
        [
            magfield_eci_t(
                model="dipole",
                r_ecef_m=s.r_ecef_m,
                lat_rad=s.lat_rad,
                lon_rad=s.lon_rad,
                alt_m=s.alt_m,
                epoch_utc=s.epoch_utc,
            )
            for s in traj
        ],
        dtype=np.float64,
    )

    rb = RigidBodyParams.from_inertia(cfg.spacecraft.inertia_kgm2)
    axes = wheel_spin_axes(cfg.wheels)
    w_state = init_wheel_state(cfg.wheels)
    q0 = lvlh_quat_from_rv(r_grid[0], v_grid[0])
    state = pack_state(q0, [0.0, 0.0, 0.0], np.zeros(3))

    rng = np.random.default_rng(77)
    mag_st = init_mag_state()
    p_st = init_pointing_state()
    d_st = init_momentum_dump_state()

    # Constant secular disturbance torque in Body frame (~2.7 uN*m -> ~0.18 N*m*s over 12 orbits)
    tau_secular = np.array([2.0e-6, -1.5e-6, 1.0e-6], dtype=np.float64)
    n_steps = round(t_end_s / dt_s)
    times_out = np.empty(n_steps, dtype=np.float64)
    max_wheel_h_out = np.empty(n_steps, dtype=np.float64)
    p_cov = np.eye(6, dtype=np.float64)
    zeros = np.zeros(3, dtype=np.float64)

    for k in range(n_steps):
        t_s = k * dt_s
        idx_f = min(t_s / env_dt, float(len(env_times) - 1) - 1e-9)
        i0 = int(idx_f)
        frac = idx_f - i0
        r_eci = (1.0 - frac) * r_grid[i0] + frac * r_grid[i0 + 1]
        v_eci = (1.0 - frac) * v_grid[i0] + frac * v_grid[i0 + 1]
        b_eci = (1.0 - frac) * b_grid[i0] + frac * b_grid[i0 + 1]

        q_t, w_t, _ = unpack_state(state)
        b_true_b = quat_rotate_vec(q_t, b_eci)
        h_body_meas = np.asarray(axes @ w_state.h_wheels_Nms, dtype=np.float64)

        active_mtq_window = enable_dump and d_st.dump_active and mtq_is_active(t_s, mtq_cfg)
        mag_rd, mag_st = sample_magnetometer(
            t_s, b_true_b, cfg.sensors.mag, mag_st, rng, mtq_active=active_mtq_window
        )

        est = Estimate(
            t_s=t_s,
            q_hat=q_t,
            omega_hat_rad_s=w_t,
            bias_hat_rad_s=zeros,
            p_cov=p_cov,
            valid=True,
            b_meas_body_T=mag_rd.b_meas_body_T if mag_rd.valid else None,
            h_wheel_meas_Nms=h_body_meas,
            wheel_saturated=w_state.any_torque_saturated or w_state.any_momentum_saturated,
        )

        ref = nadir_pointing_reference(r_eci, v_eci, p_cfg.nadir_axis_body, p_cfg.ram_axis_body)
        ctrl_out, p_st = step_pointing(
            est, ref, p_st, p_cfg, cfg.spacecraft.inertia_kgm2, dt_s
        )
        alloc = allocate_wheel_torques(
            ctrl_out.tau_bus_cmd_Nm, axes, cfg.wheels, h_wheels_Nms=w_state.h_wheels_Nms
        )
        w_state, tau_w_body, _ = step_reaction_wheels(
            w_state, alloc.tau_wheel_cmd_Nm, dt_s, cfg.wheels
        )

        if enable_dump:
            d_out, d_st = step_momentum_dump(
                est,
                d_st,
                dump_cfg,
                mtq_cfg,
                cfg.wheels.max_momentum_Nms,
                h_wheels_meas_Nms=w_state.h_wheels_Nms,
            )
            mtq_out = command_magnetorquer(
                t_s,
                d_out.dipole_cmd_Am2,
                b_true_b,
                mtq_cfg,
                enforce_duty_window=d_out.dump_active,
            )
            tau_mtq = mtq_out.torque_body_Nm
        else:
            tau_mtq = zeros

        times_out[k] = t_s
        max_wheel_h_out[k] = float(np.max(np.abs(w_state.h_wheels_Nms)))

        state = step_rigid_body(
            t_s,
            state,
            dt_s,
            rb,
            tau_wheel_Nm=tau_w_body,
            tau_mtq_Nm=tau_mtq,
            tau_dist_Nm=tau_secular,
        )

    return times_out, max_wheel_h_out, orbit_period_s


def test_12_orbit_momentum_bounded_with_dump_vs_saturates_without(tmp_path: Path) -> None:
    """Exit: >=10 orbits under secular torque saturates with dump OFF and stays bounded ON."""
    cfg = load_config(_PRESETS_DIR / "3U.yaml")
    times, h_off, t_orb = _run_12orbit_secular_sim(cfg, enable_dump=False, n_orbits=12.0)
    _, h_on, _ = _run_12orbit_secular_sim(cfg, enable_dump=True, n_orbits=12.0)

    h_max = cfg.wheels.max_momentum_Nms
    assert float(np.max(h_off)) >= h_max - 1e-6  # Saturates with dump OFF
    assert float(np.max(h_on)) < 0.85 * h_max  # Stays bounded with dump ON

    plot_path = plot_momentum_dump(
        times[::10],
        h_off[::10],
        h_on[::10],
        t_orb,
        h_max,
        tmp_path / "momentum_dump.png",
        on_frac=0.65,
        off_frac=0.25,
    )
    assert plot_path.exists() and plot_path.stat().st_size > 1000
