"""Phase 0 tests: FdirConfig, MEKF innovation/S/NIS logging, context flags, and healthy MC NIS."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import chi2

from adcs_sim.config.schema import AdcsConfig, load_config
from adcs_sim.control.mode_manager import AdcsMode
from adcs_sim.core.frames import lvlh_quat_from_rv
from adcs_sim.core.types import FdirTelemetry, MekfUpdateHistory, TruthState
from adcs_sim.environment.orbit import keplerian_to_rv_eci
from adcs_sim.sim import FaultSchedule, run_simulation

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_FDIR_CFG = _REPO_ROOT / "configs" / "fdir" / "default.yaml"
_PRESET_3U = _REPO_ROOT / "adcs_sim" / "config" / "presets" / "3U.yaml"


def _recompute_nis_and_whitened(
    innov: np.ndarray, s_mat: np.ndarray
) -> tuple[float, np.ndarray]:
    s_sym = 0.5 * (s_mat + s_mat.T)
    nis = float(innov @ np.linalg.solve(s_sym, innov))
    eigvals, eigvecs = np.linalg.eigh(s_sym)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 1e-30))
    whitened = eigvecs @ (inv_sqrt * (eigvecs.T @ innov))
    return nis, whitened


def test_fdir_config_schema_and_yaml_loading() -> None:
    cfg = load_config(_DEFAULT_FDIR_CFG)
    assert cfg.fdir.enabled is True
    assert cfg.fdir.sample_dt_s == 1.0
    assert cfg.fdir.persistence_k <= cfg.fdir.persistence_n
    assert cfg.fdir.dataset.healthy_fraction >= 0.60

    raw = cfg.model_dump()

    bad_extra = deepcopy(raw)
    bad_extra["fdir"]["unknown_param"] = 1.0
    with pytest.raises(ValidationError):
        AdcsConfig.model_validate(bad_extra)

    bad_k = deepcopy(raw)
    bad_k["fdir"]["persistence_k"] = 8
    bad_k["fdir"]["persistence_n"] = 6
    with pytest.raises(ValidationError, match="persistence_k"):
        AdcsConfig.model_validate(bad_k)

    bad_split = deepcopy(raw)
    bad_split["fdir"]["dataset"]["test_run_frac"] = 0.30
    with pytest.raises(ValidationError, match="sum to 1.0"):
        AdcsConfig.model_validate(bad_split)

    bad_preset = deepcopy(raw)
    bad_preset["fdir"]["dataset"]["test_presets"] = ["3U"]
    with pytest.raises(ValidationError, match="disjoint"):
        AdcsConfig.model_validate(bad_preset)


@pytest.mark.parametrize("log_dt_s", [0.2, 1.0])
def test_mekf_logged_nu_s_nis_consistency(log_dt_s: float) -> None:
    raw = load_config(_PRESET_3U).model_dump()
    assert raw["orbit"]["keplerian"] is not None
    base_cfg = load_config(_PRESET_3U)
    assert base_cfg.orbit.keplerian is not None
    r0, v0 = keplerian_to_rv_eci(base_cfg.orbit.keplerian)
    q_lvlh = lvlh_quat_from_rv(r0, v0)

    raw["initial"] = {"q": q_lvlh.tolist(), "omega_deg_s": [0.0, -0.06, 0.0]}
    raw["sim"] = {
        "dt_s": 0.2,
        "duration_orbits": 0.03,
        "seed": 123,
        "epoch_utc": "2026-03-20T12:00:00Z",
        "log_dt_s": log_dt_s,
    }
    cfg = AdcsConfig.model_validate(raw)

    # Inject a brief sun outlier window so both accepted and rejected updates are logged
    faults = FaultSchedule(sun_stuck_windows=((40.0, 55.0, (0.0, 1.0, 0.0)),))
    res = run_simulation(cfg, faults=faults, initial_mode=AdcsMode.NADIR_POINT)
    assert res.fdir is not None
    fdir = res.fdir
    assert fdir.updates is not None
    upd = fdir.updates

    # Check per-log-step FdirTelemetry stream
    mag_idx = np.where(fdir.mag_updated)[0]
    sun_idx = np.where(fdir.sun_updated)[0]
    assert len(mag_idx) > 0
    assert len(sun_idx) > 0

    for k in mag_idx:
        nis_re, whitened_re = _recompute_nis_and_whitened(
            fdir.mag_innov_T[k], fdir.mag_s_mat_T2[k]
        )
        assert math.isclose(nis_re, float(fdir.mag_nis[k]), rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(
            float(np.sum(fdir.mag_norm_innov[k] ** 2)), nis_re, rel_tol=1e-10, abs_tol=1e-10
        )
        np.testing.assert_allclose(fdir.mag_norm_innov[k], whitened_re, rtol=1e-9, atol=1e-9)

    for k in sun_idx:
        nis_re, whitened_re = _recompute_nis_and_whitened(fdir.sun_innov[k], fdir.sun_s_mat[k])
        assert math.isclose(nis_re, float(fdir.sun_nis[k]), rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(
            float(np.sum(fdir.sun_norm_innov[k] ** 2)), nis_re, rel_tol=1e-10, abs_tol=1e-10
        )
        np.testing.assert_allclose(fdir.sun_norm_innov[k], whitened_re, rtol=1e-9, atol=1e-9)

    # Check exact per-update MekfUpdateHistory stream (including gated rejections)
    assert np.any((upd.sensor_ids == 1) & (~upd.accepted))
    for i in range(len(upd.times_s)):
        nis_re, whitened_re = _recompute_nis_and_whitened(upd.innov[i], upd.s_mat[i])
        assert math.isclose(nis_re, float(upd.nis[i]), rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(
            float(np.sum(upd.norm_innov[i] ** 2)), nis_re, rel_tol=1e-10, abs_tol=1e-10
        )
        np.testing.assert_allclose(upd.norm_innov[i], whitened_re, rtol=1e-9, atol=1e-9)
        if not upd.accepted[i]:
            assert float(upd.att_corr_rad[i]) == 0.0


def test_filter_state_and_context_logging() -> None:
    raw = load_config(_PRESET_3U).model_dump()
    raw["sim"] = {
        "dt_s": 0.2,
        "duration_orbits": 0.03,
        "seed": 7,
        "epoch_utc": "2026-03-20T12:00:00Z",
        "log_dt_s": 0.2,
    }
    cfg = AdcsConfig.model_validate(raw)
    res = run_simulation(cfg, initial_mode=AdcsMode.DETUMBLE)
    assert res.fdir is not None
    fdir = res.fdir

    # Covariance trace decomposition
    np.testing.assert_allclose(
        fdir.cov_trace_total,
        fdir.cov_trace_att_rad2 + fdir.cov_trace_bias_rad2_s2,
        rtol=1e-12,
        atol=1e-15,
    )
    np.testing.assert_allclose(fdir.cov_trace_att_rad2, res.cov_trace_rad2, rtol=1e-12)

    # Bias derivative matches finite differences of bias_hat
    for k in range(1, len(fdir.times_s)):
        dt_step = float(fdir.times_s[k] - fdir.times_s[k - 1])
        expected_db = (fdir.bias_hat_rad_s[k] - fdir.bias_hat_rad_s[k - 1]) / dt_step
        np.testing.assert_allclose(fdir.dbias_hat_dt_rad_s2[k], expected_db, atol=1e-14)

    # Context flags: during DETUMBLE, torquer_active cycles 800ms on / 200ms off
    assert np.any(fdir.torquer_active)
    assert np.any(~fdir.torquer_active)
    np.testing.assert_array_equal(fdir.mag_blanked, fdir.torquer_active)
    assert not np.any(fdir.mag_updated & fdir.mag_blanked)

    # Eclipse consistency
    np.testing.assert_array_equal(fdir.eclipse_flag, res.sunlit_frac <= 0.05)
    assert not np.any(fdir.sun_updated & fdir.eclipse_flag)

    # Attitude correction is zero when no update occurred
    no_upd = (~fdir.mag_updated) & (~fdir.sun_updated)
    assert np.all(fdir.att_corr_mag_rad[no_upd] == 0.0)
    assert np.any(fdir.att_corr_mag_rad[~no_upd] > 0.0)


def test_truth_estimate_separation_in_fdir_telemetry() -> None:
    truth_names = {f.name for f in fields(TruthState)}
    fdir_names = {f.name for f in fields(FdirTelemetry)}
    upd_names = {f.name for f in fields(MekfUpdateHistory)}
    forbidden = truth_names | {
        "q_true",
        "omega_true_rad_s",
        "true_bias_rad_s",
        "est_err_deg",
        "pointing_err_deg",
    }
    assert fdir_names.isdisjoint(forbidden)
    assert upd_names.isdisjoint(forbidden)


def test_healthy_monte_carlo_nis_within_95pct_bounds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Phase 0 EXIT TEST: healthy Monte Carlo mag & sun NIS satisfy 95% chi2 bounds."""
    base_cfg = load_config(_PRESET_3U)
    assert base_cfg.orbit.keplerian is not None
    r0, v0 = keplerian_to_rv_eci(base_cfg.orbit.keplerian)
    q_lvlh = lvlh_quat_from_rv(r0, v0)

    n_runs = 30
    mag_run_means: list[float] = []
    sun_run_means: list[float] = []

    for run_id in range(n_runs):
        raw = base_cfg.model_dump()
        raw["initial"] = {"q": q_lvlh.tolist(), "omega_deg_s": [0.0, -0.06, 0.0]}
        raw["environment"]["mag_model"] = "dipole"
        raw["sim"] = {
            "dt_s": 0.2,
            "duration_orbits": 0.04,  # ~227 s per run
            "seed": 5000 + run_id,
            "epoch_utc": "2026-03-20T12:00:00Z",
            "log_dt_s": 0.2,
        }
        cfg = AdcsConfig.model_validate(raw)
        res = run_simulation(cfg, initial_mode=AdcsMode.NADIR_POINT)
        assert res.fdir is not None and res.fdir.updates is not None
        upd = res.fdir.updates

        # Skip initial 30 s transient after bootstrap
        mag_mask = (upd.sensor_ids == 0) & (upd.times_s >= 30.0)
        sun_mask = (upd.sensor_ids == 1) & (upd.times_s >= 30.0)
        assert np.sum(mag_mask) > 100
        assert np.sum(sun_mask) > 100
        mag_run_means.append(float(np.mean(upd.nis[mag_mask])))
        sun_run_means.append(float(np.mean(upd.nis[sun_mask])))

    mean_mag_nis = float(np.mean(mag_run_means))
    mean_sun_nis = float(np.mean(sun_run_means))

    # Conservative 95% chi2 bounds across n_runs independent realizations
    mag_lo = float(chi2.ppf(0.025, df=3 * n_runs)) / n_runs
    mag_hi = float(chi2.ppf(0.975, df=3 * n_runs)) / n_runs
    sun_lo = float(chi2.ppf(0.025, df=2 * n_runs)) / n_runs
    sun_hi = float(chi2.ppf(0.975, df=2 * n_runs)) / n_runs

    with capsys.disabled():
        print(
            f"\n[Phase 0 Exit] N={n_runs} healthy MC runs | "
            f"Mag NIS mean={mean_mag_nis:.4f} (95% chi2 bounds [{mag_lo:.4f}, {mag_hi:.4f}]) | "
            f"Sun NIS mean={mean_sun_nis:.4f} (95% chi2 bounds [{sun_lo:.4f}, {sun_hi:.4f}])"
        )

    assert mag_lo <= mean_mag_nis <= mag_hi, (
        f"Mag NIS mean {mean_mag_nis:.4f} outside 95% bounds [{mag_lo:.4f}, {mag_hi:.4f}]"
    )
    assert sun_lo <= mean_sun_nis <= sun_hi, (
        f"Sun NIS mean {mean_sun_nis:.4f} outside 95% bounds [{sun_lo:.4f}, {sun_hi:.4f}]"
    )
    assert math.isfinite(mean_mag_nis) and math.isfinite(mean_sun_nis)
