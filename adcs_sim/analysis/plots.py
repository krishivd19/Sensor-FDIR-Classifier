"""Matplotlib plotting utilities for ADCS simulation telemetry."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike


def plot_detumble(
    times_s: ArrayLike,
    omega_deg_s: ArrayLike,
    dipole_cmd_Am2: ArrayLike,
    orbit_period_s: float,
    out_path: str | Path,
    *,
    exit_thresh_deg_s: float | None = None,
) -> Path:
    """Save a 2-panel plot of |omega| (deg/s) and dipole commands (A*m^2) vs. orbits."""
    t_orb = np.asarray(times_s, dtype=np.float64) / orbit_period_s
    w = np.asarray(omega_deg_s, dtype=np.float64)
    w_norm = np.linalg.norm(w, axis=1)
    m = np.asarray(dipole_cmd_Am2, dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax1.plot(t_orb, w_norm, label="|omega| (deg/s)", color="tab:blue", linewidth=1.5)
    if exit_thresh_deg_s is not None:
        ax1.axhline(
            exit_thresh_deg_s,
            color="tab:green",
            linestyle="--",
            linewidth=1.0,
            label=f"Exit threshold ({exit_thresh_deg_s} deg/s)",
        )
    ax1.set_ylabel("|omega| [deg/s]")
    ax1.set_title("B-dot Detumble Performance")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    for idx, label in enumerate(("m_x", "m_y", "m_z")):
        ax2.plot(t_orb, m[:, idx], label=label, linewidth=1.0, alpha=0.85)
    ax2.set_xlabel("Time [orbits]")
    ax2.set_ylabel("Dipole Cmd [A·m²]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_momentum_dump(
    times_s: ArrayLike,
    h_norm_off_Nms: ArrayLike,
    h_norm_on_Nms: ArrayLike,
    orbit_period_s: float,
    max_momentum_Nms: float,
    out_path: str | Path,
    *,
    on_frac: float | None = None,
    off_frac: float | None = None,
) -> Path:
    """Plot wheel momentum magnitude over multiple orbits with momentum dumping OFF vs ON."""
    t_orb = np.asarray(times_s, dtype=np.float64) / orbit_period_s
    h_off = np.asarray(h_norm_off_Nms, dtype=np.float64) * 1000.0
    h_on = np.asarray(h_norm_on_Nms, dtype=np.float64) * 1000.0
    h_max_mNms = max_momentum_Nms * 1000.0

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(t_orb, h_off, label="Dumping OFF (saturates)", color="tab:red", linewidth=1.5)
    ax.plot(t_orb, h_on, label="Dumping ON (bounded)", color="tab:blue", linewidth=1.5)
    ax.axhline(
        h_max_mNms,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=f"Per-wheel capacity ({h_max_mNms:.1f} mN·m·s)",
    )
    if on_frac is not None:
        ax.axhline(
            on_frac * h_max_mNms,
            color="tab:orange",
            linestyle=":",
            linewidth=1.0,
            label=f"Dump ON ({on_frac * 100:.0f}%)",
        )
    if off_frac is not None:
        ax.axhline(
            off_frac * h_max_mNms,
            color="tab:green",
            linestyle=":",
            linewidth=1.0,
            label=f"Dump OFF ({off_frac * 100:.0f}%)",
        )
    ax.set_xlabel("Time [orbits]")
    ax.set_ylabel("Max |h_wheel| [mN·m·s]")
    ax.set_title("Reaction Wheel Momentum Management (Secular Disturbance)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_mission_summary(
    times_s: ArrayLike,
    omega_rad_s: ArrayLike,
    pointing_err_deg: ArrayLike,
    est_err_deg: ArrayLike,
    h_wheels_Nms: ArrayLike,
    dipole_cmd_Am2: ArrayLike,
    modes: tuple[str, ...],
    orbit_period_s: float,
    max_momentum_Nms: float,
    out_dir: str | Path,
) -> list[Path]:
    """Generate mission attitude/rates and actuator summary plots in out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_orb = np.asarray(times_s, dtype=np.float64) / orbit_period_s
    w_deg = np.degrees(np.asarray(omega_rad_s, dtype=np.float64))
    pt_err = np.asarray(pointing_err_deg, dtype=np.float64)
    est_err = np.asarray(est_err_deg, dtype=np.float64)
    hw = np.asarray(h_wheels_Nms, dtype=np.float64) * 1000.0
    dip = np.asarray(dipole_cmd_Am2, dtype=np.float64)

    # 1. Attitude error & body rates
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax1.plot(t_orb, pt_err, label="Pointing Error [deg]", color="tab:blue", linewidth=1.3)
    ax1.plot(t_orb, est_err, label="MEKF Est Error [deg]", color="tab:orange", linewidth=1.1)
    ax1.set_yscale("log")
    ax1.set_ylabel("Angle Error [deg]")
    ax1.set_title(f"Closed-Loop Attitude & Rate Telemetry (Final Mode: {modes[-1]})")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="upper right")

    for i, lbl in enumerate(("wx", "wy", "wz")):
        ax2.plot(t_orb, w_deg[:, i], label=lbl, linewidth=1.0)
    ax2.set_xlabel("Time [orbits]")
    ax2.set_ylabel("Body Rate [deg/s]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    p_att = out / "attitude_rates.png"
    fig1.tight_layout()
    fig1.savefig(p_att, dpi=150)
    plt.close(fig1)

    # 2. Wheel momenta & magnetorquer dipoles
    fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    for j in range(hw.shape[1]):
        ax3.plot(t_orb, hw[:, j], label=f"Wheel {j}", linewidth=1.1)
    h_max_m = max_momentum_Nms * 1000.0
    ax3.axhline(h_max_m, color="k", linestyle="--", linewidth=0.9, label="Capacity")
    ax3.axhline(-h_max_m, color="k", linestyle="--", linewidth=0.9)
    ax3.set_ylabel("Wheel Momentum [mN·m·s]")
    ax3.set_title("Reaction Wheel & Magnetorquer Telemetry")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right")

    for i, lbl in enumerate(("mx", "my", "mz")):
        ax4.plot(t_orb, dip[:, i], label=lbl, linewidth=0.9, alpha=0.85)
    ax4.set_xlabel("Time [orbits]")
    ax4.set_ylabel("MTQ Dipole [A·m²]")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="upper right")

    p_act = out / "actuators.png"
    fig2.tight_layout()
    fig2.savefig(p_act, dpi=150)
    plt.close(fig2)

    return [p_att, p_act]


def plot_montecarlo_histograms(
    settling_orbits: ArrayLike,
    pointing_err_p95_deg: ArrayLike,
    peak_wheel_frac: ArrayLike,
    out_path: str | Path,
) -> Path:
    """Plot 3-panel histograms for Monte Carlo dispersion metrics."""
    s_orb = np.asarray(settling_orbits, dtype=np.float64)
    p95 = np.asarray(pointing_err_p95_deg, dtype=np.float64)
    w_frac = np.asarray(peak_wheel_frac, dtype=np.float64) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    valid_s = s_orb[np.isfinite(s_orb)]
    axes[0].hist(valid_s if valid_s.size > 0 else [0.0], bins=15, color="tab:blue", alpha=0.8)
    axes[0].set_title("Settling Time [orbits]")
    axes[0].set_xlabel("Orbits")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(p95, bins=15, color="tab:green", alpha=0.8)
    axes[1].set_title("Nadir Error 95th Pct [deg]")
    axes[1].set_xlabel("Degrees")
    axes[1].grid(True, alpha=0.3)

    axes[2].hist(w_frac, bins=15, color="tab:orange", alpha=0.8)
    axes[2].set_title("Peak Wheel Momentum [% cap]")
    axes[2].set_xlabel("% Capacity")
    axes[2].grid(True, alpha=0.3)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
