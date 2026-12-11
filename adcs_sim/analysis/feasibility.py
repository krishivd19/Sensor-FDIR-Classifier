"""Pre-simulation hardware/sizing feasibility checks and Markdown report generator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from adcs_sim.actuators.reaction_wheel import wheel_spin_axes
from adcs_sim.config.schema import AdcsConfig
from adcs_sim.control.bdot import auto_bdot_gain_am2_s_t
from adcs_sim.core.quaternion import axis_angle_to_quat
from adcs_sim.dynamics.disturbances import compute_disturbance_torques
from adcs_sim.environment.eclipse import illumination_fraction
from adcs_sim.environment.magfield import magfield_eci_t
from adcs_sim.environment.orbit import (
    OrbitalConstants,
    keplerian_period_s,
    propagate_orbit_trajectory,
)
from adcs_sim.environment.sun import sun_position_eci

CheckStatus = Literal["PASS", "WARN", "FAIL"]

_ORBIT_SAMPLES: int = 36
_MS_TO_S: float = 1.0e-3
_PASS_SLEW_UTIL: float = 0.85
_MIN_SAT_PASS_ORBITS: float = 2.0
_MIN_SAT_WARN_ORBITS: float = 0.5
_MIN_DETUMBLE_WARN_ORBITS: float = 4.0


@dataclass(frozen=True)
class FeasibilityCheck:
    """Single pre-simulation sizing or control sanity check."""

    name: str
    status: CheckStatus
    value_str: str
    limit_str: str
    message: str


@dataclass(frozen=True)
class FeasibilityReport:
    """Complete pre-simulation feasibility assessment."""

    spacecraft_name: str
    overall_status: CheckStatus
    orbit_period_s: float
    max_slew_rate_deg_s: float
    min_slew_time_s: float
    avg_disturbance_Nm: float
    time_to_sat_orbits: float
    est_detumble_orbits: float
    torquer_margin: float
    ctrl_bw_ratio: float
    checks: tuple[FeasibilityCheck, ...]


def analyze_feasibility(cfg: AdcsConfig) -> FeasibilityReport:
    """Run analytical and orbit-sampled pre-simulation feasibility checks."""
    j_mat = np.asarray(cfg.spacecraft.inertia_kgm2, dtype=np.float64)
    eigvals = np.linalg.eigvalsh(j_mat)
    i_min = float(eigvals[0])
    i_max = float(eigvals[2])

    axes = wheel_spin_axes(cfg.wheels)
    # Conservative 3-axis bus authority along body axes: sum_j |A_ij| * limit
    # Minimum per-axis authority over x,y,z gives guaranteed torque/momentum in any direction
    svals = np.linalg.svd(axes, compute_uv=False)
    min_sv = float(np.min(svals))
    tau_bus_max = cfg.wheels.max_torque_Nm * min_sv
    h_bus_max = cfg.wheels.max_momentum_Nms * min_sv

    # 1. Slew rate & bang-bang / trapezoidal min slew time
    max_slew_rate_rad_s = h_bus_max / i_max
    max_slew_rate_deg_s = math.degrees(max_slew_rate_rad_s)
    theta_rad = math.radians(cfg.feasibility.target_slew_deg)
    theta_tri = (max_slew_rate_rad_s**2) * i_max / max(tau_bus_max, 1e-12)
    if theta_rad <= theta_tri:
        min_slew_time_s = 2.0 * math.sqrt(theta_rad * i_max / max(tau_bus_max, 1e-12))
    else:
        min_slew_time_s = (theta_rad / max_slew_rate_rad_s) + (
            max_slew_rate_rad_s * i_max / max(tau_bus_max, 1e-12)
        )
    if min_slew_time_s <= _PASS_SLEW_UTIL * cfg.feasibility.max_slew_time_s:
        slew_status: CheckStatus = "PASS"
        slew_msg = "Reaction wheels meet slew agility target with margin."
    elif min_slew_time_s <= cfg.feasibility.max_slew_time_s:
        slew_status = "WARN"
        slew_msg = "Slew time is close to budget; limited agility margin."
    else:
        slew_status = "FAIL"
        slew_msg = "Wheels cannot complete target slew within max_slew_time_s."

    # 2. Orbit-averaged disturbance torque & time-to-saturation
    t_orb = keplerian_period_s(cfg.orbit)
    times = np.linspace(0.0, t_orb, _ORBIT_SAMPLES, endpoint=False)
    traj = propagate_orbit_trajectory(
        cfg.orbit,
        cfg.sim.epoch_utc,
        times,
        prop_mode=cfg.environment.orbit_propagator,
    )
    # Worst-case 45-deg tilt for gravity-gradient & disturbance evaluation
    q_worst = axis_angle_to_quat([0.0, 1.0, 0.0], math.radians(45.0))
    dist_mags: list[float] = []
    b_mags: list[float] = []
    res_gg_mags: list[float] = []
    for st in traj:
        b_eci = magfield_eci_t(
            model="dipole",
            r_ecef_m=st.r_ecef_m,
            lat_rad=st.lat_rad,
            lon_rad=st.lon_rad,
            alt_m=st.alt_m,
            epoch_utc=st.epoch_utc,
        )
        sun_st = sun_position_eci(st.jd_utc)
        nu = illumination_fraction(
            cfg.environment.eclipse_model,
            st.r_eci_m,
            sun_st.r_sun_eci_m,
            sun_st.sun_unit_eci,
        )
        bd = compute_disturbance_torques(
            q_truth=q_worst,
            r_eci_m=st.r_eci_m,
            v_eci_m_s=st.v_eci_m_s,
            alt_m=st.alt_m,
            b_body_T=b_eci,
            r_sun_eci_m=sun_st.r_sun_eci_m,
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
        )
        dist_mags.append(float(np.linalg.norm(bd.total_Nm)))
        b_mags.append(float(np.linalg.norm(b_eci)))
        res_gg_mags.append(
            float(np.linalg.norm(bd.gravity_gradient_Nm + bd.residual_dipole_Nm))
        )

    avg_dist = float(np.mean(dist_mags))
    h_per_orbit = avg_dist * t_orb
    time_to_sat_orbits = h_bus_max / max(h_per_orbit, 1e-18)
    if time_to_sat_orbits >= _MIN_SAT_PASS_ORBITS:
        sat_status: CheckStatus = "PASS"
        sat_msg = "Wheel momentum capacity holds multiple orbits without dumping."
    elif time_to_sat_orbits >= _MIN_SAT_WARN_ORBITS:
        sat_status = "WARN"
        sat_msg = "Frequent magnetorquer momentum dumping required (<2 orbits capacity)."
    else:
        sat_status = "FAIL"
        sat_msg = "Wheels saturate in <0.5 orbits under nominal disturbances."

    # 3. Estimated B-dot detumble time
    w0_rad_s = float(np.linalg.norm(np.radians(cfg.initial.omega_deg_s)))
    w_exit_rad_s = math.radians(cfg.modes.detumble_exit_deg_s)
    h_tumble = max(0.0, i_max * (w0_rad_s - w_exit_rad_s))
    act_s = cfg.magnetorquers.actuate_ms * _MS_TO_S
    cyc_s = (
        cfg.magnetorquers.actuate_ms
        + cfg.magnetorquers.settle_ms
        + cfg.magnetorquers.sample_ms
    ) * _MS_TO_S
    duty = act_s / cyc_s
    m_min_axis = min(cfg.magnetorquers.max_dipole_Am2)
    b_mean = float(np.mean(b_mags))
    # Geometric factor ~0.5 for average cross-product angle over tumble
    tau_det_avg = 0.5 * duty * m_min_axis * b_mean
    est_detumble_orbits = (h_tumble / max(tau_det_avg, 1e-18)) / t_orb
    if est_detumble_orbits <= min(cfg.sim.duration_orbits * 0.7, 2.5):
        det_status: CheckStatus = "PASS"
        det_msg = "Magnetorquers detumble initial spin within budget."
    elif est_detumble_orbits <= _MIN_DETUMBLE_WARN_ORBITS:
        det_status = "WARN"
        det_msg = "Detumble takes >2.5 orbits; consider larger torquers or longer sim."
    else:
        det_status = "FAIL"
        det_msg = "Insufficient magnetorquer authority for timely detumble."

    # Also evaluate auto-Bdot gain for reference sanity
    if cfg.orbit.keplerian is not None:
        a_m = OrbitalConstants.re_earth_m + cfg.orbit.keplerian.alt_km * 1000.0
        _ = auto_bdot_gain_am2_s_t(t_orb, math.radians(cfg.orbit.keplerian.inc_deg), j_mat, a_m)

    # 4. Torquer authority vs residual dipole & gravity gradient
    b_min = float(np.min(b_mags))
    tau_mtq_min = duty * m_min_axis * b_min
    tau_worst_static = max(float(np.max(res_gg_mags)), 1e-18)
    torquer_margin = tau_mtq_min / tau_worst_static
    if torquer_margin >= cfg.feasibility.min_torquer_margin:
        mtq_status: CheckStatus = "PASS"
        mtq_msg = "Torquers overpower worst-case gravity-gradient & residual dipole."
    elif torquer_margin >= 1.0:
        mtq_status = "WARN"
        mtq_msg = "Torquer margin over disturbances is tight (< min_torquer_margin)."
    else:
        mtq_status = "FAIL"
        mtq_msg = "Residual dipole / GG torque exceeds minimum magnetorquer authority."

    # 5. Control bandwidth vs sample rate sanity
    ctrl_bw_hz = cfg.control.pointing.wn_rad_s / (2.0 * math.pi)
    ctrl_bw_ratio = cfg.control.rate_hz / ctrl_bw_hz
    if ctrl_bw_ratio >= cfg.feasibility.min_bw_ratio * 2.0 and i_min > 0.0:
        bw_status: CheckStatus = "PASS"
        bw_msg = "Control sample rate provides ample phase margin above wn."
    elif ctrl_bw_ratio >= cfg.feasibility.min_bw_ratio:
        bw_status = "WARN"
        bw_msg = "Control sample rate is close to minimum Nyquist margin."
    else:
        bw_status = "FAIL"
        bw_msg = "Control rate_hz too low relative to pointing natural frequency wn_rad_s."

    checks = (
        FeasibilityCheck(
            name="Slew Agility",
            status=slew_status,
            value_str=f"{min_slew_time_s:.1f} s (max rate {max_slew_rate_deg_s:.2f} deg/s)",
            limit_str=(
                f"<= {cfg.feasibility.max_slew_time_s:.1f} s for "
                f"{cfg.feasibility.target_slew_deg:.0f} deg"
            ),
            message=slew_msg,
        ),
        FeasibilityCheck(
            name="Momentum Capacity",
            status=sat_status,
            value_str=f"{time_to_sat_orbits:.2f} orbits (dist {avg_dist:.2e} N*m)",
            limit_str=f">= {_MIN_SAT_PASS_ORBITS:.1f} orbits",
            message=sat_msg,
        ),
        FeasibilityCheck(
            name="B-dot Detumble Time",
            status=det_status,
            value_str=f"{est_detumble_orbits:.2f} orbits",
            limit_str=f"<= {min(cfg.sim.duration_orbits * 0.7, 2.5):.2f} orbits",
            message=det_msg,
        ),
        FeasibilityCheck(
            name="Torquer Disturbance Margin",
            status=mtq_status,
            value_str=f"{torquer_margin:.1f}x",
            limit_str=f">= {cfg.feasibility.min_torquer_margin:.1f}x",
            message=mtq_msg,
        ),
        FeasibilityCheck(
            name="Control / Sample Rate Ratio",
            status=bw_status,
            value_str=f"{ctrl_bw_ratio:.1f}x",
            limit_str=f">= {cfg.feasibility.min_bw_ratio:.1f}x",
            message=bw_msg,
        ),
    )

    statuses = [c.status for c in checks]
    overall: CheckStatus = (
        "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")
    )
    return FeasibilityReport(
        spacecraft_name=cfg.spacecraft.name,
        overall_status=overall,
        orbit_period_s=t_orb,
        max_slew_rate_deg_s=max_slew_rate_deg_s,
        min_slew_time_s=min_slew_time_s,
        avg_disturbance_Nm=avg_dist,
        time_to_sat_orbits=time_to_sat_orbits,
        est_detumble_orbits=est_detumble_orbits,
        torquer_margin=torquer_margin,
        ctrl_bw_ratio=ctrl_bw_ratio,
        checks=checks,
    )


def render_feasibility_markdown(report: FeasibilityReport) -> str:
    """Format FeasibilityReport as a clean Markdown document."""
    lines = [
        f"# ADCS Feasibility Report — {report.spacecraft_name}",
        "",
        f"**Overall Status:** `{report.overall_status}`  ",
        (
            f"**Nominal Orbit Period:** `{report.orbit_period_s:.1f} s` "
            f"(`{report.orbit_period_s / 60.0:.2f} min`)"
        ),
        "",
        "| Check | Status | Computed Value | Target / Limit | Assessment |",
        "|---|---|---|---|---|",
    ]
    for chk in report.checks:
        lines.append(
            f"| {chk.name} | **{chk.status}** | {chk.value_str} | {chk.limit_str} | {chk.message} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_feasibility_md(report: FeasibilityReport, out_path: str | Path) -> Path:
    """Write feasibility.md to disk."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_feasibility_markdown(report), encoding="utf-8")
    return out
