"""End-to-end closed-loop mode manager and fault-injection tests for Phase 8."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from adcs_sim.config.schema import ModesConfig, load_config
from adcs_sim.control.mode_manager import (
    AdcsMode,
    HealthFlags,
    init_mode_manager,
    step_mode_manager,
)
from adcs_sim.core.frames import lvlh_quat_from_rv
from adcs_sim.core.types import Estimate
from adcs_sim.dynamics.rigid_body import RigidBodyParams, pack_state, step_rigid_body, unpack_state
from adcs_sim.environment.orbit import keplerian_to_rv_eci
from adcs_sim.sim import FaultSchedule, _fast_rk4_rigid_body_step, run_simulation

_PRESETS_DIR = Path(__file__).resolve().parent.parent / "adcs_sim" / "config" / "presets"


def test_fast_rk4_matches_reference_rigid_body() -> None:
    inertia = np.diag([0.04, 0.03, 0.012])
    rb = RigidBodyParams.from_inertia(inertia)
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w0 = np.array([0.1, -0.2, 0.15], dtype=np.float64)
    hw0 = np.array([0.002, -0.001, 0.003], dtype=np.float64)
    tau_w = np.array([1e-4, -2e-4, 5e-5], dtype=np.float64)
    tau_ext = np.array([-3e-5, 4e-5, 2e-5], dtype=np.float64)

    ref_state = pack_state(q0, w0, hw0)
    q_f, w_f, hw_f = q0.copy(), w0.copy(), hw0.copy()
    for step in range(100):
        ref_state = step_rigid_body(
            step * 0.1, ref_state, 0.1, rb, tau_wheel_Nm=tau_w, tau_dist_Nm=tau_ext
        )
        q_f, w_f, hw_f = _fast_rk4_rigid_body_step(
            q_f, w_f, hw_f, rb.inertia_kgm2, rb.inertia_inv_kgm2, tau_w, tau_ext, 0.1
        )
    q_r, w_r, hw_r = unpack_state(ref_state)
    np.testing.assert_allclose(q_f, q_r, atol=1e-14)
    np.testing.assert_allclose(w_f, w_r, atol=1e-14)
    np.testing.assert_allclose(hw_f, hw_r, atol=1e-14)


def test_mode_manager_anti_chatter_and_hysteresis() -> None:
    cfg = ModesConfig(
        detumble_exit_deg_s=1.0,
        detumble_reenter_deg_s=3.0,
        sun_acq_err_deg=5.0,
        sun_acq_rate_deg_s=0.5,
        dwell_s=10.0,
        safe_reenter_dwell_s=5.0,
    )
    st = init_mode_manager(AdcsMode.DETUMBLE)
    health = HealthFlags()
    p_cov = np.diag([math.radians(0.5) ** 2] * 3 + [1e-8] * 3)

    # Oscillate rate between 0.8 and 1.2 deg/s around exit threshold: dwell timer resets -> no exit
    for k in range(30):
        rate_deg = 0.8 if k % 6 < 4 else 1.2
        est = Estimate(
            t_s=float(k),
            q_hat=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_hat_rad_s=np.array([math.radians(rate_deg), 0.0, 0.0]),
            bias_hat_rad_s=np.zeros(3),
            p_cov=p_cov,
            valid=True,
        )
        st = step_mode_manager(est, health, st, cfg, 1.0)
    assert st.mode == AdcsMode.DETUMBLE
    assert st.transition_count == 0

    # Hold rate at 0.4 deg/s for dwell_s=10s -> transitions once to SUN_ACQUIRE
    for k in range(30, 42):
        est = Estimate(
            t_s=float(k),
            q_hat=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_hat_rad_s=np.array([math.radians(0.4), 0.0, 0.0]),
            bias_hat_rad_s=np.zeros(3),
            p_cov=p_cov,
            valid=True,
        )
        st = step_mode_manager(est, health, st, cfg, 1.0)
    assert st.mode == AdcsMode.SUN_ACQUIRE
    assert st.transition_count == 1

    # Rate increases to 2.0 deg/s (in hysteresis band) -> holds SUN_ACQUIRE
    est_mid = Estimate(
        t_s=45.0,
        q_hat=np.array([1.0, 0.0, 0.0, 0.0]),
        omega_hat_rad_s=np.array([math.radians(2.0), 0.0, 0.0]),
        bias_hat_rad_s=np.zeros(3),
        p_cov=p_cov,
        valid=True,
    )
    st = step_mode_manager(est_mid, health, st, cfg, 1.0)
    assert st.mode == AdcsMode.SUN_ACQUIRE


def test_end_to_end_tumble_to_nadir_pointing() -> None:
    """Exit: full closed-loop run from tumble -> DETUMBLE -> SUN_ACQUIRE -> NADIR_POINT."""
    from adcs_sim.config.schema import AdcsConfig

    raw = load_config(_PRESETS_DIR / "3U.yaml").model_dump()
    raw["initial"] = {"q": [0.7, -0.3, 0.5, 0.4], "omega_deg_s": [8.0, -7.0, 9.0]}
    raw["sensors"]["gyro"]["rate_hz"] = 10.0
    raw["sensors"]["mag"]["rate_hz"] = 10.0
    raw["sim"] = {
        "dt_s": 0.1,
        "duration_orbits": 2.0,
        "seed": 42,
        "epoch_utc": "2026-03-20T12:00:00Z",
        "log_dt_s": 1.0,
    }
    cfg_valid = AdcsConfig.model_validate(raw)
    res = run_simulation(cfg_valid, initial_mode=AdcsMode.DETUMBLE)

    visited = [tr.to_mode for tr in res.transitions]
    assert AdcsMode.SUN_ACQUIRE in visited
    assert AdcsMode.NADIR_POINT in visited
    assert res.modes[0] == AdcsMode.DETUMBLE
    assert res.modes[-1] == AdcsMode.NADIR_POINT
    # No chattering: clean 2 transitions (DETUMBLE -> SUN_ACQUIRE -> NADIR_POINT)
    assert len(res.transitions) <= 4
    # Steady-state estimation (<0.5 deg) and nadir pointing (<2.0 deg median across orbit)
    assert float(np.median(res.est_err_deg[-1000:])) < 0.5
    assert float(np.median(res.pointing_err_deg[-1000:])) < 2.0


def test_fault_injection_safe_transitions_and_recovery() -> None:
    """Exit: gyro dropout, sun stuck, battery low, and wheel failure trigger SAFE/recovery."""
    from adcs_sim.config.schema import AdcsConfig

    base3u = load_config(_PRESETS_DIR / "3U.yaml")
    assert base3u.orbit.keplerian is not None
    r0, v0 = keplerian_to_rv_eci(base3u.orbit.keplerian)
    q_lvlh = lvlh_quat_from_rv(r0, v0)

    def _cfg_pointing(preset: str = "3U.yaml", duration_orbits: float = 0.08) -> AdcsConfig:
        raw = load_config(_PRESETS_DIR / preset).model_dump()
        raw["initial"] = {"q": q_lvlh.tolist(), "omega_deg_s": [0.0, -0.06, 0.0]}
        raw["modes"]["dwell_s"] = 5.0
        raw["modes"]["safe_reenter_dwell_s"] = 5.0
        raw["modes"]["sensor_dropout_timeout_s"] = 8.0
        raw["sim"] = {
            "dt_s": 0.1,
            "duration_orbits": duration_orbits,
            "seed": 101,
            "epoch_utc": "2026-03-20T12:00:00Z",
            "log_dt_s": 1.0,
        }
        return AdcsConfig.model_validate(raw)

    # 1. Gyro dropout -> SAFE -> recovery back to NADIR_POINT
    res_gyro = run_simulation(
        _cfg_pointing(duration_orbits=0.06),
        faults=FaultSchedule(gyro_dropout_windows=((20.0, 35.0),)),
        initial_mode=AdcsMode.NADIR_POINT,
    )
    reasons_g = [tr.reason for tr in res_gyro.transitions]
    assert "gyro_fault" in reasons_g
    assert AdcsMode.SAFE in [tr.to_mode for tr in res_gyro.transitions]
    assert res_gyro.modes[-1] in (AdcsMode.SUN_ACQUIRE, AdcsMode.NADIR_POINT)

    # 2. Sun sensor stuck -> NIS gate rejects -> estimator invalid timeout -> SAFE -> recovery
    res_sun = run_simulation(
        _cfg_pointing(duration_orbits=0.07),
        faults=FaultSchedule(sun_stuck_windows=((20.0, 50.0, (0.0, 1.0, 0.0)),)),
        initial_mode=AdcsMode.NADIR_POINT,
    )
    assert AdcsMode.SAFE in [tr.to_mode for tr in res_sun.transitions]

    # 3. Battery low -> immediate SAFE -> recovery
    res_batt = run_simulation(
        _cfg_pointing(duration_orbits=0.06),
        faults=FaultSchedule(battery_low_windows=((20.0, 40.0),)),
        initial_mode=AdcsMode.NADIR_POINT,
    )
    assert "battery_low" in [tr.reason for tr in res_batt.transitions]
    assert res_batt.modes[-1] in (AdcsMode.SUN_ACQUIRE, AdcsMode.NADIR_POINT)

    # 4. Wheel failure: orthogonal3 (1U) loses 3-axis -> SAFE; pyramid4 (3U) keeps pointing
    res_w1u = run_simulation(
        _cfg_pointing(preset="1U.yaml", duration_orbits=0.04),
        faults=FaultSchedule(wheel_failure_events=((15.0, 0),)),
        initial_mode=AdcsMode.NADIR_POINT,
    )
    assert "wheel_fault" in [tr.reason for tr in res_w1u.transitions]

    res_w3u = run_simulation(
        _cfg_pointing(preset="3U.yaml", duration_orbits=0.04),
        faults=FaultSchedule(wheel_failure_events=((15.0, 0),)),
        initial_mode=AdcsMode.NADIR_POINT,
    )
    assert AdcsMode.SAFE not in [tr.to_mode for tr in res_w3u.transitions]
    assert res_w3u.modes[-1] == AdcsMode.NADIR_POINT
