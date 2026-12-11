"""Parallel Monte Carlo dispersion runner and pass/fail report generator."""

from __future__ import annotations

import csv
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

from adcs_sim.analysis.metrics import compute_sim_metrics
from adcs_sim.config.schema import AdcsConfig
from adcs_sim.control.mode_manager import AdcsMode
from adcs_sim.core.quaternion import quat_normalize
from adcs_sim.sim import run_simulation


@dataclass(frozen=True)
class MonteCarloRunOutcome:
    """Single Monte Carlo dispersion realization outcome."""

    run_id: int
    seed: int
    init_omega_deg_s: float
    settling_orbits: float | None
    pointing_err_p95_deg: float
    peak_wheel_frac: float
    mtq_active_frac: float
    final_mode: AdcsMode
    passed: bool


@dataclass(frozen=True)
class MonteCarloSummary:
    """Aggregated Monte Carlo campaign summary."""

    n_runs: int
    n_passed: int
    pass_rate: float
    outcomes: tuple[MonteCarloRunOutcome, ...]


def _build_dispersed_config(base_cfg: AdcsConfig, run_id: int) -> tuple[AdcsConfig, int, float]:
    """Deterministically perturb spacecraft, initial state, and epoch for run_id."""
    mc = base_cfg.montecarlo
    seed = base_cfg.sim.seed + run_id + 1
    rng = np.random.default_rng(seed)

    raw: dict[str, Any] = base_cfg.model_dump()

    # Random isotropic initial attitude & tumble magnitude in [min, max]
    q_rand = quat_normalize(rng.normal(size=4))
    w_mag = float(rng.uniform(mc.tumble_min_deg_s, mc.tumble_max_deg_s))
    w_dir = rng.normal(size=3)
    w_dir = w_dir / max(1e-12, float(np.linalg.norm(w_dir)))
    w_vec = (w_mag * w_dir).tolist()
    raw["initial"]["q"] = q_rand.tolist()
    raw["initial"]["omega_deg_s"] = w_vec

    # Inertia perturbation preserving symmetry, SPD, and triangle inequality
    j_nom = np.asarray(base_cfg.spacecraft.inertia_kgm2, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(j_nom)
    scales = 1.0 + rng.uniform(-mc.inertia_rel_err, mc.inertia_rel_err, size=3)
    eig_pert = np.sort(np.maximum(1e-6, eigvals * scales))
    if eig_pert[0] + eig_pert[1] <= eig_pert[2]:
        eig_pert[2] = 0.95 * (eig_pert[0] + eig_pert[1])
    j_pert = eigvecs @ np.diag(eig_pert) @ eigvecs.T
    j_pert = 0.5 * (j_pert + j_pert.T)
    raw["spacecraft"]["inertia_kgm2"] = [[float(x) for x in row] for row in j_pert]

    # CG offset & residual dipole dispersion
    cg_nom = np.asarray(base_cfg.spacecraft.cg_offset_m, dtype=np.float64)
    raw["spacecraft"]["cg_offset_m"] = (
        cg_nom + rng.normal(scale=mc.cg_offset_sigma_m, size=3)
    ).tolist()

    dip_nom = np.asarray(base_cfg.spacecraft.residual_dipole_Am2, dtype=np.float64)
    raw["spacecraft"]["residual_dipole_Am2"] = (
        dip_nom + rng.normal(scale=mc.dipole_dispersion_Am2, size=3)
    ).tolist()

    # Epoch shift
    shift_days = float(rng.uniform(0.0, mc.epoch_span_days))
    raw["sim"]["epoch_utc"] = base_cfg.sim.epoch_utc + timedelta(days=shift_days)
    raw["sim"]["seed"] = seed

    return AdcsConfig.model_validate(raw), seed, w_mag


def _run_single_mc(args: tuple[dict[str, Any], int, float, float]) -> MonteCarloRunOutcome:
    raw_cfg, run_id, max_p95_deg, max_wheel_frac = args
    base_cfg = AdcsConfig.model_validate(raw_cfg)
    disp_cfg, seed, w_mag = _build_dispersed_config(base_cfg, run_id)
    res = run_simulation(disp_cfg, initial_mode=AdcsMode.DETUMBLE)
    metrics = compute_sim_metrics(disp_cfg, res)

    passed = (
        metrics.final_mode == AdcsMode.NADIR_POINT
        and metrics.pointing_err_p95_deg <= max_p95_deg
        and metrics.peak_wheel_frac <= max_wheel_frac
    )
    return MonteCarloRunOutcome(
        run_id=run_id,
        seed=seed,
        init_omega_deg_s=w_mag,
        settling_orbits=metrics.settling_orbits,
        pointing_err_p95_deg=metrics.pointing_err_p95_deg,
        peak_wheel_frac=metrics.peak_wheel_frac,
        mtq_active_frac=metrics.mtq_active_frac,
        final_mode=metrics.final_mode,
        passed=passed,
    )


def run_montecarlo(
    cfg: AdcsConfig,
    *,
    n_runs: int | None = None,
    max_workers: int | None = None,
    max_p95_deg: float = 5.0,
    max_wheel_frac: float = 0.98,
) -> MonteCarloSummary:
    """Execute parallel Monte Carlo dispersion runs using multiprocessing."""
    runs = cfg.montecarlo.n_runs if hasattr(cfg.montecarlo, "n_runs") else cfg.montecarlo.num_runs
    if n_runs is not None:
        runs = n_runs
    workers = cfg.montecarlo.max_workers if max_workers is None else max_workers
    raw_dict = cfg.model_dump()
    tasks = [(raw_dict, i, max_p95_deg, max_wheel_frac) for i in range(runs)]

    if workers <= 1 or runs == 1:
        outcomes = [_run_single_mc(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, runs)) as pool:
            outcomes = list(pool.map(_run_single_mc, tasks))

    n_passed = sum(1 for o in outcomes if o.passed)
    return MonteCarloSummary(
        n_runs=runs,
        n_passed=n_passed,
        pass_rate=n_passed / max(1, runs),
        outcomes=tuple(outcomes),
    )


def write_montecarlo_outputs(
    summary: MonteCarloSummary, out_dir: str | Path
) -> tuple[Path, Path]:
    """Write montecarlo.csv and montecarlo.md pass/fail table."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "montecarlo.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "run_id",
                "seed",
                "init_omega_deg_s",
                "settling_orbits",
                "pointing_err_p95_deg",
                "peak_wheel_frac",
                "mtq_active_frac",
                "final_mode",
                "passed",
            ]
        )
        for o in summary.outcomes:
            writer.writerow(
                [
                    o.run_id,
                    o.seed,
                    round(o.init_omega_deg_s, 3),
                    "" if o.settling_orbits is None else round(o.settling_orbits, 4),
                    round(o.pointing_err_p95_deg, 4),
                    round(o.peak_wheel_frac, 4),
                    round(o.mtq_active_frac, 4),
                    o.final_mode.value,
                    o.passed,
                ]
            )

    md_path = out / "montecarlo.md"
    p95_vals = [o.pointing_err_p95_deg for o in summary.outcomes]
    wf_vals = [o.peak_wheel_frac * 100.0 for o in summary.outcomes]
    settle_vals = [o.settling_orbits for o in summary.outcomes if o.settling_orbits is not None]
    mean_settle = f"{float(np.mean(settle_vals)):.3f} orb" if settle_vals else "N/A"
    lines = [
        "# Monte Carlo Pass/Fail Summary",
        "",
        (
            f"- **Runs Passed:** `{summary.n_passed} / {summary.n_runs}` "
            f"(`{summary.pass_rate * 100:.1f}%`)"
        ),
        f"- **Mean Settling Time:** `{mean_settle}`",
        (
            f"- **95th-Pct Nadir Error (median / max):** "
            f"`{float(np.median(p95_vals)):.3f}°` / `{float(np.max(p95_vals)):.3f}°`"
        ),
        (
            f"- **Peak Wheel Momentum (median / max):** "
            f"`{float(np.median(wf_vals)):.1f}%` / `{float(np.max(wf_vals)):.1f}%`"
        ),
        "",
        (
            "| Run | Seed | Init |w| [deg/s] | Settling [orb] | Nadir p95 [deg] | "
            "Peak Wheel [%] | MTQ Active [%] | Final Mode | Result |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for o in summary.outcomes:
        s_str = f"{o.settling_orbits:.3f}" if o.settling_orbits is not None else "—"
        res_str = "**PASS**" if o.passed else "**FAIL**"
        lines.append(
            f"| {o.run_id} | {o.seed} | {o.init_omega_deg_s:.2f} | {s_str} | "
            f"{o.pointing_err_p95_deg:.3f} | {o.peak_wheel_frac * 100:.1f} | "
            f"{o.mtq_active_frac * 100:.1f} | `{o.final_mode.value}` | {res_str} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    _ = math.isfinite(0.0)
    return md_path, csv_path
