"""Tests for 3D Earth orbit and spacecraft attitude visualization."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from adcs_sim.analysis.viz3d import (
    _cuboid_proportions_from_inertia,
    export_earth_orbit_html,
    plot_earth_orbit_3d,
)
from adcs_sim.config.schema import AdcsConfig, load_config
from adcs_sim.environment.orbit import OrbitalConstants
from adcs_sim.sim import run_simulation

_PRESETS_DIR = Path(__file__).resolve().parent.parent / "adcs_sim" / "config" / "presets"


def test_cuboid_proportions_from_inertia_1u_vs_3u() -> None:
    cfg_1u = load_config(_PRESETS_DIR / "1U.yaml")
    cfg_3u = load_config(_PRESETS_DIR / "3U.yaml")

    dims_1u = _cuboid_proportions_from_inertia(cfg_1u)
    dims_3u = _cuboid_proportions_from_inertia(cfg_3u)

    # 1U is nearly cubic; 3U is elongated along body Z
    assert max(dims_1u) == 1.0
    assert min(dims_1u) > 0.7
    assert dims_3u[2] == 1.0
    assert dims_3u[0] < 0.6 and dims_3u[1] < 0.6


def test_sim_result_logs_orbit_and_exports_3d_visualizations(tmp_path: Path) -> None:
    raw = load_config(_PRESETS_DIR / "3U.yaml").model_dump()
    raw["sim"]["duration_orbits"] = 0.25
    raw["sim"]["log_dt_s"] = 5.0
    cfg = AdcsConfig.model_validate(raw)

    res = run_simulation(cfg)
    n = len(res.times_s)
    assert res.r_eci_m.shape == (n, 3)
    assert res.v_eci_m_s.shape == (n, 3)
    assert res.sun_unit_eci.shape == (n, 3)

    r_norms_km = np.linalg.norm(res.r_eci_m, axis=1) / 1000.0
    expected_r_km = OrbitalConstants.re_earth_m / 1000.0 + 500.0
    assert float(np.min(r_norms_km)) > expected_r_km - 30.0
    assert float(np.max(r_norms_km)) < expected_r_km + 30.0
    np.testing.assert_allclose(np.linalg.norm(res.sun_unit_eci, axis=1), 1.0, atol=1e-9)

    png_path = plot_earth_orbit_3d(res, cfg, tmp_path / "earth_orbit_3d.png")
    html_path = export_earth_orbit_html(res, cfg, tmp_path / "earth_orbit_3d.html", max_frames=80)

    assert png_path.exists() and png_path.stat().st_size > 10_000
    assert html_path.exists()

    html_text = html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "<script src=" not in html_text
    match = re.search(r"const D = (\{.*?\});", html_text)
    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["name"] == "3U-CubeSat"
    assert len(payload["r_km"]) == len(payload["q_true"]) == len(payload["times_s"])
    assert len(payload["times_s"]) <= 81
