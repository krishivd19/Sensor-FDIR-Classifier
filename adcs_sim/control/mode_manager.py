"""ADCS flight mode state machine: DETUMBLE -> SUN_ACQUIRE -> NADIR_POINT + SAFE.

Rule 2 compliance: step_mode_manager accepts ONLY Estimate and HealthFlags,
never TruthState.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from adcs_sim.config.schema import ModesConfig
from adcs_sim.core.types import Estimate


class AdcsMode(str, Enum):
    """Operational ADCS flight software modes."""

    DETUMBLE = "DETUMBLE"
    SUN_ACQUIRE = "SUN_ACQUIRE"
    NADIR_POINT = "NADIR_POINT"
    SAFE = "SAFE"


@dataclass(frozen=True)
class HealthFlags:
    """Subsystem health telemetry consumed by the ModeManager (no truth state)."""

    battery_low: bool = False
    gyro_fault: bool = False
    mag_fault: bool = False
    sun_fault: bool = False
    wheel_fault: bool = False


@dataclass(frozen=True)
class ModeTransition:
    """Logged mode transition event."""

    t_s: float
    from_mode: AdcsMode
    to_mode: AdcsMode
    reason: str


@dataclass(frozen=True)
class ModeManagerState:
    """State and anti-chatter dwell timers for ModeManager."""

    mode: AdcsMode
    last_transition_t_s: float
    detumble_exit_timer_s: float
    sun_acq_timer_s: float
    wheel_sat_timer_s: float
    invalid_est_timer_s: float
    safe_recover_timer_s: float
    transition_log: tuple[ModeTransition, ...]

    @property
    def transition_count(self) -> int:
        return len(self.transition_log)


def init_mode_manager(
    initial_mode: AdcsMode = AdcsMode.DETUMBLE,
    t0_s: float = 0.0,
) -> ModeManagerState:
    """Initialize ModeManager state machine."""
    return ModeManagerState(
        mode=initial_mode,
        last_transition_t_s=float(t0_s),
        detumble_exit_timer_s=0.0,
        sun_acq_timer_s=0.0,
        wheel_sat_timer_s=0.0,
        invalid_est_timer_s=0.0,
        safe_recover_timer_s=0.0,
        transition_log=(),
    )


def _transition(
    state: ModeManagerState,
    t_s: float,
    target: AdcsMode,
    reason: str,
) -> ModeManagerState:
    log = state.transition_log + (
        ModeTransition(t_s=t_s, from_mode=state.mode, to_mode=target, reason=reason),
    )
    return ModeManagerState(
        mode=target,
        last_transition_t_s=t_s,
        detumble_exit_timer_s=0.0,
        sun_acq_timer_s=0.0,
        wheel_sat_timer_s=0.0,
        invalid_est_timer_s=0.0,
        safe_recover_timer_s=0.0,
        transition_log=log,
    )


def step_mode_manager(
    estimate: Estimate,
    health: HealthFlags,
    state: ModeManagerState,
    cfg: ModesConfig,
    dt_s: float,
    *,
    sun_err_deg: float | None = None,
) -> ModeManagerState:
    """Evaluate mode transition guards with hysteresis and dwell timers from Estimate only."""
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}.")

    t_s = float(estimate.t_s)
    omega_est_deg_s = math.degrees(float(np.linalg.norm(estimate.omega_hat_rad_s)))
    att_cov_deg = math.degrees(
        math.sqrt(max(0.0, float(np.trace(estimate.p_cov[:3, :3]))))
    )

    wheel_sat_timer = state.wheel_sat_timer_s + dt_s if estimate.wheel_saturated else 0.0
    est_bad = (not estimate.valid) or (att_cov_deg > cfg.max_att_cov_deg)
    invalid_est_timer = state.invalid_est_timer_s + dt_s if est_bad else 0.0

    # 1. Fault / SAFE entry checks from any non-SAFE mode
    if state.mode != AdcsMode.SAFE:
        if health.battery_low:
            return _transition(state, t_s, AdcsMode.SAFE, "battery_low")
        if health.gyro_fault or health.wheel_fault or health.sun_fault:
            if health.gyro_fault:
                reason = "gyro_fault"
            elif health.sun_fault:
                reason = "sun_fault"
            else:
                reason = "wheel_fault"
            return _transition(state, t_s, AdcsMode.SAFE, reason)
        if state.mode in (AdcsMode.SUN_ACQUIRE, AdcsMode.NADIR_POINT):
            if omega_est_deg_s > cfg.detumble_reenter_deg_s:
                return _transition(state, t_s, AdcsMode.SAFE, "high_rate_reenter")
            if wheel_sat_timer >= cfg.wheel_sat_timeout_s:
                return _transition(state, t_s, AdcsMode.SAFE, "wheel_saturation_timeout")
            if invalid_est_timer >= cfg.sensor_dropout_timeout_s:
                return _transition(state, t_s, AdcsMode.SAFE, "estimator_invalid_timeout")

    # 2. Mode-specific forward / recovery transitions
    if state.mode == AdcsMode.DETUMBLE:
        can_exit = (
            omega_est_deg_s < cfg.detumble_exit_deg_s
            and estimate.valid
            and not health.gyro_fault
            and not health.battery_low
            and not health.wheel_fault
        )
        det_timer = state.detumble_exit_timer_s + dt_s if can_exit else 0.0
        if det_timer >= cfg.dwell_s:
            return _transition(state, t_s, AdcsMode.SUN_ACQUIRE, "detumble_complete")
        return ModeManagerState(
            mode=state.mode,
            last_transition_t_s=state.last_transition_t_s,
            detumble_exit_timer_s=det_timer,
            sun_acq_timer_s=0.0,
            wheel_sat_timer_s=wheel_sat_timer,
            invalid_est_timer_s=invalid_est_timer,
            safe_recover_timer_s=0.0,
            transition_log=state.transition_log,
        )

    if state.mode == AdcsMode.SUN_ACQUIRE:
        sun_ok = (
            estimate.valid
            and estimate.sun_valid
            and sun_err_deg is not None
            and sun_err_deg < cfg.sun_acq_err_deg
            and omega_est_deg_s < cfg.sun_acq_rate_deg_s
            and att_cov_deg <= cfg.max_att_cov_deg
        )
        sun_timer = state.sun_acq_timer_s + dt_s if sun_ok else 0.0
        if sun_timer >= cfg.dwell_s:
            return _transition(state, t_s, AdcsMode.NADIR_POINT, "sun_acquired")
        return ModeManagerState(
            mode=state.mode,
            last_transition_t_s=state.last_transition_t_s,
            detumble_exit_timer_s=0.0,
            sun_acq_timer_s=sun_timer,
            wheel_sat_timer_s=wheel_sat_timer,
            invalid_est_timer_s=invalid_est_timer,
            safe_recover_timer_s=0.0,
            transition_log=state.transition_log,
        )

    if state.mode == AdcsMode.NADIR_POINT:
        return ModeManagerState(
            mode=state.mode,
            last_transition_t_s=state.last_transition_t_s,
            detumble_exit_timer_s=0.0,
            sun_acq_timer_s=0.0,
            wheel_sat_timer_s=wheel_sat_timer,
            invalid_est_timer_s=invalid_est_timer,
            safe_recover_timer_s=0.0,
            transition_log=state.transition_log,
        )

    # SAFE mode recovery once hardware faults clear and rate stabilizes
    faults_clear = (
        not health.battery_low
        and not health.gyro_fault
        and not health.sun_fault
        and not health.wheel_fault
        and not estimate.wheel_saturated
    )
    safe_timer = state.safe_recover_timer_s + dt_s if faults_clear else 0.0
    if safe_timer >= cfg.safe_reenter_dwell_s:
        if omega_est_deg_s >= cfg.detumble_exit_deg_s or not estimate.valid:
            return _transition(state, t_s, AdcsMode.DETUMBLE, "safe_to_detumble")
        return _transition(state, t_s, AdcsMode.SUN_ACQUIRE, "safe_to_sun_acquire")

    return ModeManagerState(
        mode=state.mode,
        last_transition_t_s=state.last_transition_t_s,
        detumble_exit_timer_s=0.0,
        sun_acq_timer_s=0.0,
        wheel_sat_timer_s=wheel_sat_timer,
        invalid_est_timer_s=invalid_est_timer,
        safe_recover_timer_s=safe_timer,
        transition_log=state.transition_log,
    )
