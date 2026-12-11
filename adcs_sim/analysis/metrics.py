"""Simulation telemetry metrics, CSV exporter, and Markdown summary report writer."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adcs_sim.analysis.feasibility import FeasibilityReport, render_feasibility_markdown
from adcs_sim.config.schema import AdcsConfig
from adcs_sim.control.mode_manager import AdcsMode
from adcs_sim.sim import SimResult


@dataclass(frozen=True)
class SimMetrics:
    """Quantitative performance summary of a closed-loop ADCS simulation."""

    settling_time_s: float | None
    settling_orbits: float | None
    pointing_err_p95_deg: float
    pointing_err_rms_deg: float
    est_err_rms_deg: float
    peak_wheel_momentum_Nms: float
    peak_wheel_frac: float
    mtq_active_frac: float
    transition_count: int
    final_mode: AdcsMode


def compute_sim_metrics(cfg: AdcsConfig, res: SimResult) -> SimMetrics:
    """Compute mission performance metrics from a SimResult."""
    nadir_indices = [i for i, m in enumerate(res.modes) if m == AdcsMode.NADIR_POINT]
    if nadir_indices:
        t_settle = float(res.times_s[nadir_indices[0]])
        settling_time_s: float | None = t_settle
        settling_orbits: float | None = t_settle / res.orbit_period_s
        nadir_errs = res.pointing_err_deg[nadir_indices]
        p95 = float(np.percentile(nadir_errs, 95))
        rms = math.sqrt(float(np.mean(np.square(nadir_errs))))
    else:
        settling_time_s = None
        settling_orbits = None
        p95 = float(np.percentile(res.pointing_err_deg, 95))
        rms = math.sqrt(float(np.mean(np.square(res.pointing_err_deg))))

    est_rms = math.sqrt(float(np.mean(np.square(res.est_err_deg))))
    peak_h = float(np.max(np.abs(res.h_wheels_Nms)))
    peak_frac = peak_h / cfg.wheels.max_momentum_Nms
    mtq_frac = float(np.mean(np.linalg.norm(res.dipole_cmd_Am2, axis=1) > 1e-6))

    return SimMetrics(
        settling_time_s=settling_time_s,
        settling_orbits=settling_orbits,
        pointing_err_p95_deg=p95,
        pointing_err_rms_deg=rms,
        est_err_rms_deg=est_rms,
        peak_wheel_momentum_Nms=peak_h,
        peak_wheel_frac=peak_frac,
        mtq_active_frac=mtq_frac,
        transition_count=len(res.transitions),
        final_mode=res.modes[-1],
    )


def save_telemetry_csv(res: SimResult, out_path: str | Path) -> Path:
    """Write closed-loop simulation telemetry to CSV."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_wheels = res.h_wheels_Nms.shape[1]
    headers = [
        "t_s",
        "mode",
        "pointing_err_deg",
        "est_err_deg",
        "cov_trace_rad2",
        "sunlit_frac",
        "wx_deg_s",
        "wy_deg_s",
        "wz_deg_s",
        "mx_Am2",
        "my_Am2",
        "mz_Am2",
    ] + [f"h_wheel_{i}_Nms" for i in range(n_wheels)]

    w_deg = np.degrees(res.omega_true_rad_s)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for i in range(len(res.times_s)):
            row: list[str | float] = [
                round(float(res.times_s[i]), 6),
                res.modes[i].value,
                round(float(res.pointing_err_deg[i]), 6),
                round(float(res.est_err_deg[i]), 6),
                float(res.cov_trace_rad2[i]),
                round(float(res.sunlit_frac[i]), 4),
                round(float(w_deg[i, 0]), 6),
                round(float(w_deg[i, 1]), 6),
                round(float(w_deg[i, 2]), 6),
                round(float(res.dipole_cmd_Am2[i, 0]), 6),
                round(float(res.dipole_cmd_Am2[i, 1]), 6),
                round(float(res.dipole_cmd_Am2[i, 2]), 6),
            ] + [round(float(res.h_wheels_Nms[i, j]), 8) for j in range(n_wheels)]
            writer.writerow(row)
    return out


def write_report_md(
    cfg: AdcsConfig,
    feas: FeasibilityReport,
    metrics: SimMetrics,
    res: SimResult,
    plot_paths: list[Path],
    out_path: str | Path,
) -> Path:
    """Write combined simulation report.md."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    settle_str = (
        f"{metrics.settling_time_s:.1f} s ({metrics.settling_orbits:.3f} orbits)"
        if metrics.settling_time_s is not None and metrics.settling_orbits is not None
        else "Did not reach NADIR_POINT"
    )
    lines = [
        f"# ADCS Simulation Report — {cfg.spacecraft.name}",
        "",
        "## Mission Performance Metrics",
        (
            f"- **Final Mode:** `{metrics.final_mode.value}` "
            f"(transitions: `{metrics.transition_count}`)"
        ),
        f"- **Nadir Settling Time:** {settle_str}",
        (
            f"- **Pointing Error (95th percentile / RMS):** "
            f"`{metrics.pointing_err_p95_deg:.3f}°` / `{metrics.pointing_err_rms_deg:.3f}°`"
        ),
        f"- **MEKF Estimation RMS Error:** `{metrics.est_err_rms_deg:.3f}°`",
        (
            f"- **Peak Wheel Momentum:** `{metrics.peak_wheel_momentum_Nms * 1e3:.3f} mN·m·s` "
            f"(`{metrics.peak_wheel_frac * 100:.1f}%` of "
            f"`{cfg.wheels.max_momentum_Nms * 1e3:.1f} mN·m·s`)"
        ),
        f"- **Magnetorquer Active Duty Fraction:** `{metrics.mtq_active_frac * 100:.1f}%`",
        "",
        "## Mode Transition Log",
        "| Time [s] | Orbit | From | To | Reason |",
        "|---|---|---|---|---|",
    ]
    for tr in res.transitions:
        lines.append(
            f"| {tr.t_s:.1f} | {tr.t_s / res.orbit_period_s:.3f} | "
            f"{tr.from_mode.value} | {tr.to_mode.value} | `{tr.reason}` |"
        )
    if not res.transitions:
        lines.append("| — | — | — | — | No transitions |")
    lines.extend(["", "## Generated Plots"])
    for p in plot_paths:
        lines.append(f"- [{p.name}]({p.name})")
    lines.extend(["", "---", "", render_feasibility_markdown(feas)])
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
