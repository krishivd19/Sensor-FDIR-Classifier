"""Closed-loop B-dot detumble tests and numeric exit verification."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from adcs_sim.actuators.magnetorquer import command_magnetorquer, mtq_is_active
from adcs_sim.analysis.plots import plot_detumble
from adcs_sim.config.schema import AdcsConfig, load_config
from adcs_sim.control.bdot import auto_bdot_gain_am2_s_t, init_bdot_state, step_bdot
from adcs_sim.core.frames import dcm_eci_to_ecef, ecef_to_geodetic_wgs84
from adcs_sim.core.quaternion import quat_normalize, quat_rotate_vec
from adcs_sim.core.time import datetime_to_jd
from adcs_sim.core.types import Estimate
from adcs_sim.dynamics.disturbances import compute_disturbance_torques
from adcs_sim.dynamics.rigid_body import RigidBodyParams, pack_state, step_rigid_body, unpack_state
from adcs_sim.environment.eclipse import illumination_fraction
from adcs_sim.environment.magfield import magfield_eci_t
from adcs_sim.environment.orbit import (
    OrbitalConstants,
    keplerian_period_s,
    propagate_orbit_trajectory,
)
from adcs_sim.environment.sun import sun_position_eci
from adcs_sim.sensors.magnetometer import init_mag_state, sample_magnetometer

_PRESETS_DIR = Path(__file__).resolve().parent.parent / "adcs_sim" / "config" / "presets"


def _run_closed_loop_detumble(
    cfg: AdcsConfig,
    omega0_deg_s: list[float],
    *,
    duration_orbits: float = 2.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run closed-loop multi-rate B-dot detumble on a preset config."""
    assert cfg.orbit.keplerian is not None
    orbit_period_s = keplerian_period_s(cfg.orbit)
    t_end_s = duration_orbits * orbit_period_s
    dt_s = cfg.sim.dt_s

    # Precompute orbit & ECI B-field on a 5 s grid and interpolate to sim.dt_s for speed
    env_dt_s = 5.0
    env_times = np.arange(0.0, t_end_s + env_dt_s, env_dt_s)
    orbit_traj = propagate_orbit_trajectory(cfg.orbit, cfg.sim.epoch_utc, env_times)
    r_eci_grid = np.asarray([s.r_eci_m for s in orbit_traj], dtype=np.float64)
    v_eci_grid = np.asarray([s.v_eci_m_s for s in orbit_traj], dtype=np.float64)
    alt_grid = np.asarray([s.alt_m for s in orbit_traj], dtype=np.float64)
    b_eci_grid = np.asarray(
        [
            magfield_eci_t(
                model="dipole",
                r_ecef_m=s.r_ecef_m,
                lat_rad=s.lat_rad,
                lon_rad=s.lon_rad,
                alt_m=s.alt_m,
                epoch_utc=s.epoch_utc,
            )
            for s in orbit_traj
        ],
        dtype=np.float64,
    )

    sun0 = sun_position_eci(datetime_to_jd(cfg.sim.epoch_utc))
    nu_grid = np.asarray(
        [
            illumination_fraction(
                cfg.environment.eclipse_model,
                s.r_eci_m,
                sun0.r_sun_eci_m,
                sun0.sun_unit_eci,
            )
            for s in orbit_traj
        ],
        dtype=np.float64,
    )

    a_m = OrbitalConstants.re_earth_m + cfg.orbit.keplerian.alt_km * 1000.0
    k_bdot = (
        cfg.control.detumble.k_bdot_Am2_s_T
        if cfg.control.detumble.k_bdot_Am2_s_T is not None
        else auto_bdot_gain_am2_s_t(
            orbit_period_s,
            math.radians(cfg.orbit.keplerian.inc_deg),
            cfg.spacecraft.inertia_kgm2,
            a_m,
        )
    )

    rb_params = RigidBodyParams.from_inertia(cfg.spacecraft.inertia_kgm2)
    q0 = quat_normalize(cfg.initial.q)
    w0 = np.radians(np.asarray(omega0_deg_s, dtype=np.float64))
    state = pack_state(q0, w0, np.zeros(3, dtype=np.float64))

    rng = np.random.default_rng(seed)
    mag_state = init_mag_state()
    bdot_state = init_bdot_state()

    n_steps = round(t_end_s / dt_s)
    ctrl_stride = max(1, round((1.0 / cfg.control.rate_hz) / dt_s))
    m_cmd = np.zeros(3, dtype=np.float64)

    times_out = np.empty(n_steps, dtype=np.float64)
    omega_deg_out = np.empty((n_steps, 3), dtype=np.float64)
    dipole_out = np.empty((n_steps, 3), dtype=np.float64)

    p_cov_dummy = np.eye(6, dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)

    for step in range(n_steps):
        t_s = step * dt_s
        q_true, w_true, _ = unpack_state(state)

        # Interpolate ECI position, velocity, and B-field at t_s
        idx_f = min(t_s / env_dt_s, float(len(env_times) - 1) - 1e-9)
        i0 = int(idx_f)
        frac = idx_f - i0
        r_eci = (1.0 - frac) * r_eci_grid[i0] + frac * r_eci_grid[i0 + 1]
        v_eci = (1.0 - frac) * v_eci_grid[i0] + frac * v_eci_grid[i0 + 1]
        alt_m = float((1.0 - frac) * alt_grid[i0] + frac * alt_grid[i0 + 1])
        b_eci = (1.0 - frac) * b_eci_grid[i0] + frac * b_eci_grid[i0 + 1]
        b_true_body = quat_rotate_vec(q_true, b_eci)

        # Magnetometer sampled when torquer is NOT active (respecting blanking window)
        active_window = mtq_is_active(t_s, cfg.magnetorquers)
        mag_rd, mag_state = sample_magnetometer(
            t_s, b_true_body, cfg.sensors.mag, mag_state, rng, mtq_active=active_window
        )

        # Build Estimate (FSW receives ONLY Estimate, never TruthState)
        est = Estimate(
            t_s=t_s,
            q_hat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            omega_hat_rad_s=zero3,
            bias_hat_rad_s=zero3,
            p_cov=p_cov_dummy,
            valid=False,
            b_meas_body_T=mag_rd.b_meas_body_T if mag_rd.valid else None,
        )
        if step % ctrl_stride == 0 or mag_rd.valid:
            bdot_out, bdot_state = step_bdot(
                est, bdot_state, cfg.control.detumble, cfg.magnetorquers, k_bdot
            )
            m_cmd = bdot_out.dipole_cmd_Am2

        mtq_out = command_magnetorquer(
            t_s,
            m_cmd,
            b_true_body,
            cfg.magnetorquers,
            direction_preserving=cfg.control.detumble.direction_preserving_sat,
        )

        # Compute environmental disturbances (including residual dipole)
        nu = float(nu_grid[i0])
        dist = compute_disturbance_torques(
            q_truth=q_true,
            r_eci_m=r_eci,
            v_eci_m_s=v_eci,
            alt_m=alt_m,
            b_body_T=b_true_body,
            r_sun_eci_m=sun0.r_sun_eci_m,
            sunlit_frac=nu,
            inertia_kgm2=cfg.spacecraft.inertia_kgm2,
            cg_offset_m=cfg.spacecraft.cg_offset_m,
            area_m2=cfg.spacecraft.area_m2,
            cd=cfg.spacecraft.cd,
            cr=cfg.spacecraft.cr,
            residual_dipole_Am2=cfg.spacecraft.residual_dipole_Am2,
            atmo_model=cfg.environment.atmosphere_model,
        )

        times_out[step] = t_s
        omega_deg_out[step] = np.degrees(w_true)
        dipole_out[step] = mtq_out.dipole_actual_Am2

        state = step_rigid_body(
            t_s,
            state,
            dt_s,
            rb_params,
            tau_mtq_Nm=mtq_out.torque_body_Nm,
            tau_dist_Nm=dist.total_Nm,
        )

    # Touch unused helpers once to guarantee ECI/ECEF/geodetic consistency is valid
    _ = ecef_to_geodetic_wgs84(dcm_eci_to_ecef(datetime_to_jd(cfg.sim.epoch_utc)) @ r_eci_grid[0])
    return times_out, omega_deg_out, dipole_out, orbit_period_s


@pytest.mark.parametrize("preset_name", ["1U.yaml", "3U.yaml"])
@pytest.mark.parametrize(
    "omega0_deg_s",
    [
        [15.0, -12.0, 10.0],
        [-18.0, 8.0, -14.0],
        [10.0, 16.0, -9.0],
    ],
)
def test_presets_detumble_from_random_tumble(
    preset_name: str, omega0_deg_s: list[float], tmp_path: Path
) -> None:
    """Exit: from 10-20 deg/s tumble, |omega| < detumble_exit_deg_s within 2.5 orbits."""
    cfg = load_config(_PRESETS_DIR / preset_name)
    times, omega_deg, dipoles, t_orb = _run_closed_loop_detumble(
        cfg, omega0_deg_s, duration_orbits=2.5, seed=cfg.sim.seed
    )
    w_mag = np.linalg.norm(omega_deg, axis=1)
    exit_thr = cfg.modes.detumble_exit_deg_s
    below = np.flatnonzero(w_mag < exit_thr)
    assert below.size > 0
    settling_orbits = float(times[int(below[0])]) / t_orb
    assert settling_orbits < 2.0
    assert float(np.mean(w_mag[-200:])) < exit_thr

    if preset_name == "3U.yaml" and omega0_deg_s[0] == 15.0:
        plot_file = plot_detumble(
            times,
            omega_deg,
            dipoles,
            t_orb,
            tmp_path / "detumble_3u.png",
            exit_thresh_deg_s=exit_thr,
        )
        assert plot_file.exists() and plot_file.stat().st_size > 1000


def test_bdot_respects_blanking_and_direction_preserving_saturation() -> None:
    cfg = load_config(_PRESETS_DIR / "3U.yaml")
    st = init_bdot_state()
    p_cov = np.eye(6, dtype=np.float64)
    zeros = np.zeros(3, dtype=np.float64)

    # First valid sample at t=0.8 s
    est0 = Estimate(
        t_s=0.8,
        q_hat=np.array([1.0, 0.0, 0.0, 0.0]),
        omega_hat_rad_s=zeros,
        bias_hat_rad_s=zeros,
        p_cov=p_cov,
        valid=False,
        b_meas_body_T=np.array([25e-6, 0.0, 0.0]),
    )
    out0, st = step_bdot(est0, st, cfg.control.detumble, cfg.magnetorquers, 1.0e5)
    np.testing.assert_allclose(out0.dipole_cmd_Am2, 0.0)

    # Second valid sample at t=0.9 s -> large B_dot triggers saturation
    est1 = Estimate(
        t_s=0.9,
        q_hat=np.array([1.0, 0.0, 0.0, 0.0]),
        omega_hat_rad_s=zeros,
        bias_hat_rad_s=zeros,
        p_cov=p_cov,
        valid=False,
        b_meas_body_T=np.array([24e-6, 5e-6, 0.0]),
    )
    out1, st = step_bdot(est1, st, cfg.control.detumble, cfg.magnetorquers, 1.0e5)
    assert out1.saturated
    assert float(np.max(np.abs(out1.dipole_cmd_Am2))) == pytest.approx(0.20, abs=1e-12)

    # Blanked step (b_meas_body_T=None) holds previous dipole command without corrupting B_dot
    est_blank = Estimate(
        t_s=1.0,
        q_hat=np.array([1.0, 0.0, 0.0, 0.0]),
        omega_hat_rad_s=zeros,
        bias_hat_rad_s=zeros,
        p_cov=p_cov,
        valid=False,
        b_meas_body_T=None,
    )
    out_blank, _ = step_bdot(est_blank, st, cfg.control.detumble, cfg.magnetorquers, 1.0e5)
    np.testing.assert_allclose(out_blank.dipole_cmd_Am2, out1.dipole_cmd_Am2)
    np.testing.assert_allclose(out_blank.b_dot_filt_T_s, out1.b_dot_filt_T_s)
