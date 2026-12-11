"""Typer CLI entry point for adcs-sim."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from adcs_sim.analysis.feasibility import analyze_feasibility, write_feasibility_md
from adcs_sim.analysis.metrics import compute_sim_metrics, save_telemetry_csv, write_report_md
from adcs_sim.analysis.montecarlo import run_montecarlo, write_montecarlo_outputs
from adcs_sim.analysis.plots import plot_mission_summary, plot_montecarlo_histograms
from adcs_sim.analysis.viz3d import export_earth_orbit_html, plot_earth_orbit_3d
from adcs_sim.config.schema import load_config
from adcs_sim.sim import run_simulation

app = typer.Typer(help="CubeSat ADCS Simulator CLI (adcs-sim).")

_PRESETS_DIR = Path(__file__).resolve().parent / "config" / "presets"


def _resolve_config_path(cfg_path: Path) -> Path:
    if cfg_path.exists():
        return cfg_path
    # Allow shorthand like presets/3U.yaml or 3U.yaml
    candidate = _PRESETS_DIR / cfg_path.name
    if (
        cfg_path.parent.name == "presets" or cfg_path.parent == Path(".")
    ) and candidate.exists():
        return candidate
    raise typer.BadParameter(f"Configuration file not found: {cfg_path}")


@app.command()
def validate(cfg: Annotated[Path, typer.Argument(help="Path to YAML configuration.")]) -> None:
    """Validate YAML schema and rigid-body/orbit physics sanity."""
    resolved = _resolve_config_path(cfg)
    try:
        parsed = load_config(resolved)
    except (ValidationError, ValueError) as exc:
        typer.echo(f"VALIDATION FAILED:\n{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"VALID: {parsed.spacecraft.name} | mass={parsed.spacecraft.mass_kg} kg | "
        f"wheels={parsed.wheels.config} ({parsed.wheels.num_wheels}) | "
        f"dt={parsed.sim.dt_s} s, {parsed.sim.duration_orbits} orbits"
    )


@app.command()
def feasibility(
    cfg: Annotated[Path, typer.Argument(help="Path to YAML configuration.")],
    out_dir: Annotated[Path, typer.Option("--out-dir", "-o", help="Output directory.")] = Path(
        "results"
    ),
) -> None:
    """Run pre-simulation hardware & sizing feasibility checks and save feasibility.md."""
    resolved = _resolve_config_path(cfg)
    parsed = load_config(resolved)
    rep = analyze_feasibility(parsed)
    out_path = write_feasibility_md(rep, out_dir / "feasibility.md")
    typer.echo(f"Feasibility overall: {rep.overall_status} (saved {out_path})")
    for chk in rep.checks:
        typer.echo(f"  [{chk.status}] {chk.name}: {chk.value_str} (limit {chk.limit_str})")


@app.command()
def run(
    cfg: Annotated[Path, typer.Argument(help="Path to YAML configuration.")],
    out_dir: Annotated[
        Path | None, typer.Option("--out-dir", "-o", help="Output directory.")
    ] = None,
) -> None:
    """Run feasibility checks, closed-loop ADCS simulation, plots, and report."""
    resolved = _resolve_config_path(cfg)
    parsed = load_config(resolved)
    target_dir = Path("results") / resolved.stem if out_dir is None else out_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    feas = analyze_feasibility(parsed)
    write_feasibility_md(feas, target_dir / "feasibility.md")
    typer.echo(f"Pre-sim feasibility: {feas.overall_status}")

    res = run_simulation(parsed)
    metrics = compute_sim_metrics(parsed, res)
    plot_paths = plot_mission_summary(
        res.times_s,
        res.omega_true_rad_s,
        res.pointing_err_deg,
        res.est_err_deg,
        res.h_wheels_Nms,
        res.dipole_cmd_Am2,
        tuple(m.value for m in res.modes),
        res.orbit_period_s,
        parsed.wheels.max_momentum_Nms,
        target_dir,
    )
    plot_3d = plot_earth_orbit_3d(res, parsed, target_dir / "earth_orbit_3d.png")
    html_3d = export_earth_orbit_html(res, parsed, target_dir / "earth_orbit_3d.html")
    all_outputs = [*plot_paths, plot_3d, html_3d]
    csv_path = save_telemetry_csv(res, target_dir / "telemetry.csv")
    rep_path = write_report_md(parsed, feas, metrics, res, all_outputs, target_dir / "report.md")
    elapsed = time.perf_counter() - t0

    typer.echo(
        f"Done in {elapsed:.2f} s | final_mode={metrics.final_mode.value} | "
        f"nadir_p95={metrics.pointing_err_p95_deg:.3f} deg | "
        f"peak_wheel={metrics.peak_wheel_frac * 100:.1f}%"
    )
    typer.echo(f"Outputs: {rep_path}, {csv_path}, {plot_3d}, {html_3d}")


@app.command()
def montecarlo(
    cfg: Annotated[Path, typer.Argument(help="Path to YAML configuration.")],
    runs: Annotated[int | None, typer.Option("--runs", "-n", help="Number of MC runs.")] = None,
    workers: Annotated[
        int | None, typer.Option("--workers", "-w", help="Parallel worker processes.")
    ] = None,
    out_dir: Annotated[
        Path | None, typer.Option("--out-dir", "-o", help="Output directory.")
    ] = None,
) -> None:
    """Run parallel Monte Carlo dispersion campaign and output pass/fail table."""
    resolved = _resolve_config_path(cfg)
    parsed = load_config(resolved)
    target_dir = Path("results") / f"{resolved.stem}_mc" if out_dir is None else out_dir

    summary = run_montecarlo(parsed, n_runs=runs, max_workers=workers)
    md_path, csv_path = write_montecarlo_outputs(summary, target_dir)
    hist_path = plot_montecarlo_histograms(
        [
            o.settling_orbits if o.settling_orbits is not None else float("nan")
            for o in summary.outcomes
        ],
        [o.pointing_err_p95_deg for o in summary.outcomes],
        [o.peak_wheel_frac for o in summary.outcomes],
        target_dir / "montecarlo_hist.png",
    )
    typer.echo(
        f"Monte Carlo: {summary.n_passed}/{summary.n_runs} passed ({summary.pass_rate * 100:.1f}%)"
    )
    typer.echo(f"Outputs: {md_path}, {csv_path}, {hist_path}")


@app.command("new-config")
def new_config(
    out_path: Annotated[Path, typer.Argument(help="Destination YAML path.")],
    preset: Annotated[
        str, typer.Option("--preset", "-p", help="Preset: 1U, 2U, 3U, or 6U.")
    ] = "3U",
) -> None:
    """Create a starter YAML config from a built-in CubeSat preset."""
    src = _PRESETS_DIR / f"{preset}.yaml"
    if not src.exists():
        raise typer.BadParameter(f"Unknown preset '{preset}'. Choose from 1U, 2U, 3U, 6U.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out_path)
    typer.echo(f"Created {out_path} from preset {preset}")


@app.command()
def viz3d(
    cfg: Annotated[Path, typer.Argument(help="Path to YAML configuration.")],
    out_dir: Annotated[
        Path | None, typer.Option("--out-dir", "-o", help="Output directory.")
    ] = None,
) -> None:
    """Run closed-loop simulation and export 3D Earth orbit/attitude PNG and interactive HTML."""
    resolved = _resolve_config_path(cfg)
    parsed = load_config(resolved)
    target_dir = Path("results") / resolved.stem if out_dir is None else out_dir
    res = run_simulation(parsed)
    png_path = plot_earth_orbit_3d(res, parsed, target_dir / "earth_orbit_3d.png")
    html_path = export_earth_orbit_html(res, parsed, target_dir / "earth_orbit_3d.html")
    typer.echo(f"3D Earth visualizations saved: {png_path}, {html_path}")
