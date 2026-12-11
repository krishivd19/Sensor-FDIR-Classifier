"""Tests for Phase 9 feasibility, metrics, Monte Carlo, presets, and CLI."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from adcs_sim.analysis.feasibility import analyze_feasibility, write_feasibility_md
from adcs_sim.analysis.montecarlo import run_montecarlo, write_montecarlo_outputs
from adcs_sim.analysis.plots import plot_montecarlo_histograms
from adcs_sim.cli import app
from adcs_sim.config.schema import AdcsConfig, load_config

_PRESETS_DIR = Path(__file__).resolve().parent.parent / "adcs_sim" / "config" / "presets"


@pytest.mark.parametrize("preset_name", ["1U.yaml", "2U.yaml", "3U.yaml", "6U.yaml"])
def test_all_presets_validate_and_pass_feasibility(preset_name: str, tmp_path: Path) -> None:
    cfg = load_config(_PRESETS_DIR / preset_name)
    rep = analyze_feasibility(cfg)
    assert rep.overall_status in ("PASS", "WARN")
    assert all(c.status != "FAIL" for c in rep.checks)
    md_path = write_feasibility_md(rep, tmp_path / "feasibility.md")
    assert md_path.exists() and "ADCS Feasibility Report" in md_path.read_text(encoding="utf-8")


def test_infeasible_config_flags_fail() -> None:
    raw = load_config(_PRESETS_DIR / "3U.yaml").model_dump()
    raw["wheels"]["max_torque_Nm"] = 1.0e-6
    raw["wheels"]["max_momentum_Nms"] = 5.0e-5
    raw["spacecraft"]["residual_dipole_Am2"] = [0.5, 0.5, 0.5]
    bad_cfg = AdcsConfig.model_validate(raw)
    rep = analyze_feasibility(bad_cfg)
    assert rep.overall_status == "FAIL"
    statuses = {c.name: c.status for c in rep.checks}
    assert statuses["Slew Agility"] == "FAIL"
    assert statuses["Momentum Capacity"] == "FAIL"
    assert statuses["Torquer Disturbance Margin"] == "FAIL"


def test_parallel_montecarlo_outputs(tmp_path: Path) -> None:
    raw = load_config(_PRESETS_DIR / "3U.yaml").model_dump()
    raw["sim"]["duration_orbits"] = 1.5
    raw["initial"]["omega_deg_s"] = [6.0, -5.0, 7.0]
    raw["montecarlo"]["tumble_min_deg_s"] = 4.0
    raw["montecarlo"]["tumble_max_deg_s"] = 8.0
    cfg = AdcsConfig.model_validate(raw)

    summary = run_montecarlo(cfg, n_runs=4, max_workers=2)
    assert summary.n_runs == 4
    assert summary.n_passed >= 3
    md_p, csv_p = write_montecarlo_outputs(summary, tmp_path / "mc")
    hist_p = plot_montecarlo_histograms(
        [
            o.settling_orbits if o.settling_orbits is not None else float("nan")
            for o in summary.outcomes
        ],
        [o.pointing_err_p95_deg for o in summary.outcomes],
        [o.peak_wheel_frac for o in summary.outcomes],
        tmp_path / "mc" / "montecarlo_hist.png",
    )
    assert md_p.exists() and csv_p.exists() and hist_p.exists()


def test_cli_commands_and_3u_out_of_box(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. validate & new-config & feasibility
    res_val = runner.invoke(app, ["validate", str(_PRESETS_DIR / "3U.yaml")])
    assert res_val.exit_code == 0 and "VALID:" in res_val.stdout

    gen_cfg = tmp_path / "custom.yaml"
    res_new = runner.invoke(app, ["new-config", str(gen_cfg), "--preset", "2U"])
    assert res_new.exit_code == 0 and gen_cfg.exists()

    res_feas = runner.invoke(app, ["feasibility", str(gen_cfg), "--out-dir", str(tmp_path / "f")])
    assert res_feas.exit_code == 0 and (tmp_path / "f" / "feasibility.md").exists()

    # 2. End-to-end CLI entry point: adcs-sim run presets/3U.yaml
    exe = Path(sys.executable).parent / "adcs-sim.exe"
    cmd = [
        str(exe) if exe.exists() else "adcs-sim",
        "run",
        "presets/3U.yaml",
        "--out-dir",
        str(tmp_path / "run_3U"),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "run_3U" / "report.md").exists()
    assert (tmp_path / "run_3U" / "feasibility.md").exists()
    assert (tmp_path / "run_3U" / "telemetry.csv").exists()
    assert (tmp_path / "run_3U" / "attitude_rates.png").exists()
    assert (tmp_path / "run_3U" / "actuators.png").exists()
    assert (tmp_path / "run_3U" / "earth_orbit_3d.png").exists()
    assert (tmp_path / "run_3U" / "earth_orbit_3d.html").exists()
    assert elapsed < 180.0
