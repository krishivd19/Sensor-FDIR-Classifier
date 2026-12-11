"""Cross-validation against independent DOP853 RW feedback reference and analytical eclipse."""

from __future__ import annotations

import csv
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from adcs_sim.actuators.allocation import allocate_wheel_torques
from adcs_sim.actuators.reaction_wheel import (
    init_wheel_state,
    step_reaction_wheels,
    wheel_spin_axes,
)
from adcs_sim.config.schema import (
    KeplerianOrbitConfig,
    OrbitConfig,
    PointingControlConfig,
    WheelFrictionConfig,
    WheelsConfig,
)
from adcs_sim.control.pd_pointing import init_pointing_state, step_pd_pointing
from adcs_sim.control.references import quaternion_slew_reference
from adcs_sim.core.quaternion import (
    quat_error,
    quat_kinematics_rhs,
    quat_normalize,
    quat_to_axis_angle,
)
from adcs_sim.core.time import datetime_to_jd
from adcs_sim.core.types import Estimate
from adcs_sim.dynamics.rigid_body import RigidBodyParams, pack_state, step_rigid_body, unpack_state
from adcs_sim.environment.eclipse import illumination_fraction
from adcs_sim.environment.orbit import (
    OrbitalConstants,
    keplerian_period_s,
    propagate_orbit_trajectory,
)
from adcs_sim.environment.sun import orbit_beta_angle_rad, sun_position_eci

_DATA_DIR = Path(__file__).parent / "data"


def generate_dop853_rw_reference(out_csv: Path) -> None:
    """Generate independent DOP853 reference trajectory for 3-axis RW feedback stabilization."""
    j_mat = np.diag([0.04, 0.035, 0.015])
    j_inv = np.linalg.inv(j_mat)
    wn = 0.25
    zeta = 0.707
    kp = 2.0 * (wn**2) * j_mat
    kd = 2.0 * zeta * wn * j_mat
    tau_max = 0.002

    q0 = quat_normalize([0.85, -0.30, 0.35, 0.25])
    w0 = np.array([0.08, -0.05, 0.06], dtype=np.float64)
    hw0 = np.zeros(3, dtype=np.float64)
    y0 = np.concatenate([q0, w0, hw0])

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        q = quat_normalize(y[:4])
        w = y[4:7]
        hw = y[7:10]
        qe = quat_error(q, [1.0, 0.0, 0.0, 0.0])
        tau_bus = -(kp @ qe[1:]) - (kd @ w) + np.cross(w, j_mat @ w + hw)
        tau_w = np.clip(-tau_bus, -tau_max, tau_max)
        q_dot = quat_kinematics_rhs(q, w)
        w_dot = j_inv @ (-np.cross(w, j_mat @ w + hw) - tau_w)
        return np.concatenate([q_dot, w_dot, tau_w])

    t_eval = np.arange(0.0, 60.5, 0.5)
    sol = solve_ivp(rhs, (0.0, 60.0), y0, method="DOP853", t_eval=t_eval, rtol=1e-11, atol=1e-13)
    assert sol.success

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t_s", "qw", "qx", "qy", "qz", "wx", "wy", "wz", "hx", "hy", "hz"])
        for i in range(t_eval.size):
            q_i = quat_normalize(sol.y[:4, i])
            writer.writerow(
                [float(t_eval[i])]
                + [float(v) for v in q_i]
                + [float(v) for v in sol.y[4:7, i]]
                + [float(v) for v in sol.y[7:10, i]]
            )


def test_cross_validate_rw_feedback_against_dop853_reference(tmp_path: Path) -> None:
    """Cross-validate adcs-sim PD + orthogonal RW + RK4 plant vs independent DOP853 solver."""
    ref_csv = _DATA_DIR / "basilisk_rw_feedback_ref.csv"
    if not ref_csv.exists():
        generate_dop853_rw_reference(ref_csv)

    with ref_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    t_ref = np.array([float(r["t_s"]) for r in rows], dtype=np.float64)
    q_ref_arr = np.array(
        [[float(r["qw"]), float(r["qx"]), float(r["qy"]), float(r["qz"])] for r in rows],
        dtype=np.float64,
    )
    hw_ref_arr = np.array(
        [[float(r["hx"]), float(r["hy"]), float(r["hz"])] for r in rows],
        dtype=np.float64,
    )

    j_mat = np.diag([0.04, 0.035, 0.015])
    rb = RigidBodyParams.from_inertia(j_mat)
    w_cfg = WheelsConfig(
        config="orthogonal3",
        max_torque_Nm=0.002,
        max_momentum_Nms=0.05,
        inertia_kgm2=2.0e-5,
        friction=WheelFrictionConfig(coulomb_Nm=0.0, viscous_Nms=0.0),
        motor_tau_s=0.0,
    )
    p_cfg = PointingControlConfig(wn_rad_s=0.25, zeta=0.707, mode="pd", use_gyroscopic_ff=True)
    axes = wheel_spin_axes(w_cfg)
    w_state = init_wheel_state(w_cfg)
    p_state = init_pointing_state()
    ref = quaternion_slew_reference([1.0, 0.0, 0.0, 0.0])

    q0 = quat_normalize([0.85, -0.30, 0.35, 0.25])
    state = pack_state(q0, [0.08, -0.05, 0.06], [0.0, 0.0, 0.0])
    dt_s = 0.02
    n_steps = round(60.0 / dt_s)
    sample_stride = round(0.5 / dt_s)

    q_sim_list: list[np.ndarray] = []
    hw_sim_list: list[np.ndarray] = []
    p_cov = np.eye(6, dtype=np.float64)
    zeros = np.zeros(3, dtype=np.float64)

    for k in range(n_steps + 1):
        q, w, hw = unpack_state(state)
        if k % sample_stride == 0:
            q_sim_list.append(q)
            hw_sim_list.append(hw)
        if k == n_steps:
            break
        est = Estimate(
            t_s=k * dt_s,
            q_hat=q,
            omega_hat_rad_s=w,
            bias_hat_rad_s=zeros,
            p_cov=p_cov,
            valid=True,
            h_wheel_meas_Nms=hw,
        )
        out, p_state = step_pd_pointing(est, ref, p_state, p_cfg, j_mat, dt_s)
        alloc = allocate_wheel_torques(out.tau_bus_cmd_Nm, axes, w_cfg)
        w_state, tau_w_body, _ = step_reaction_wheels(w_state, alloc.tau_wheel_cmd_Nm, dt_s, w_cfg)
        state = step_rigid_body(k * dt_s, state, dt_s, rb, tau_wheel_Nm=tau_w_body)

    att_diffs_deg = np.array(
        [
            math.degrees(quat_to_axis_angle(quat_error(q_sim_list[i], q_ref_arr[i]))[1])
            for i in range(len(t_ref))
        ]
    )
    hw_diffs_mNms = np.linalg.norm(np.asarray(hw_sim_list) - hw_ref_arr, axis=1) * 1000.0

    # Discrete 50 Hz ZOH control vs continuous DOP853 peaks at ~0.076 deg during slew
    # transient and settles to < 1e-4 deg at t = 60 s.
    assert float(np.max(att_diffs_deg)) < 0.1
    assert float(att_diffs_deg[-1]) < 0.001
    assert float(np.max(hw_diffs_mNms)) < 0.02

    # Verify plot helper writes comparison figure cleanly
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax1.plot(t_ref, att_diffs_deg, color="tab:blue")
    ax1.set_ylabel("|q_sim - q_DOP853| [deg]")
    ax1.set_title("Cross-Validation: adcs-sim vs. Independent DOP853 RW Feedback")
    ax1.grid(True, alpha=0.3)
    ax2.plot(t_ref, hw_diffs_mNms, color="tab:orange")
    ax2.set_ylabel("|h_sim - h_DOP853| [mN·m·s]")
    ax2.set_xlabel("Time [s]")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(tmp_path / "xval.png", dpi=120)
    plt.close(fig)


def test_cross_validate_analytical_cylindrical_eclipse_vs_orbit() -> None:
    """Cross-validate propagated orbit eclipse fraction vs analytical spherical geometry."""
    epoch = datetime(2026, 3, 20, 12, 0, 0, tzinfo=timezone.utc)
    sun = sun_position_eci(datetime_to_jd(epoch))
    kep = KeplerianOrbitConfig(
        alt_km=500.0, inc_deg=97.4, raan_deg=30.0, ecc=0.0, argp_deg=0.0, ta_deg=0.0
    )
    t_orb = keplerian_period_s(OrbitConfig(keplerian=kep))
    times = np.linspace(0.0, t_orb, 720, endpoint=False)
    traj = propagate_orbit_trajectory(OrbitConfig(keplerian=kep), epoch, times)

    sim_frac = float(
        np.mean(
            [
                1.0
                - illumination_fraction(
                    "cylindrical", s.r_eci_m, sun.r_sun_eci_m, sun.sun_unit_eci
                )
                for s in traj
            ]
        )
    )
    beta_rad = orbit_beta_angle_rad(traj[0].r_eci_m, traj[0].v_eci_m_s, sun.sun_unit_eci)
    a_m = OrbitalConstants.re_earth_m + 500e3
    cos_half = math.sqrt(1.0 - (OrbitalConstants.re_earth_m / a_m) ** 2) / math.cos(beta_rad)
    analytical_frac = math.acos(cos_half) / math.pi
    assert abs(sim_frac - analytical_frac) < 0.005
