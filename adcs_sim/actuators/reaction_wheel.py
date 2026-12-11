"""Reaction wheel cluster model: torque/momentum limits, friction, and motor lag."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.config.schema import WheelsConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

_COULOMB_SMOOTH_RAD_S: float = 0.05


@dataclass(frozen=True)
class WheelClusterState:
    """Internal state and saturation flags of the N-wheel reaction wheel cluster."""

    h_wheels_Nms: FloatArray
    tau_motor_Nm: FloatArray
    torque_saturated: BoolArray
    momentum_saturated: BoolArray

    @property
    def any_torque_saturated(self) -> bool:
        return bool(np.any(self.torque_saturated))

    @property
    def any_momentum_saturated(self) -> bool:
        return bool(np.any(self.momentum_saturated))


def wheel_spin_axes(cfg: WheelsConfig) -> FloatArray:
    """Return 3xN matrix A_w whose columns are unit spin axes in the Body frame."""
    if cfg.config == "orthogonal3":
        return np.eye(3, dtype=np.float64)

    if cfg.config == "pyramid4":
        beta = math.radians(cfg.pyramid_angle_deg)
        c_b, s_b = math.cos(beta), math.sin(beta)
        azimuths = (0.25 * math.pi, 0.75 * math.pi, 1.25 * math.pi, 1.75 * math.pi)
        cols = [
            np.array([c_b * math.cos(phi), c_b * math.sin(phi), s_b], dtype=np.float64)
            for phi in azimuths
        ]
        return np.column_stack(cols).astype(np.float64)

    if cfg.config == "custom_axes":
        assert cfg.axes is not None
        return np.array(np.asarray(cfg.axes, dtype=np.float64).T, dtype=np.float64, copy=True)

    raise ValueError(f"Unsupported wheel configuration '{cfg.config}'.")


def init_wheel_state(
    cfg: WheelsConfig,
    initial_momenta_Nms: ArrayLike | None = None,
) -> WheelClusterState:
    """Initialize reaction wheel cluster state."""
    n = cfg.num_wheels
    if initial_momenta_Nms is None:
        h0 = np.zeros(n, dtype=np.float64)
    else:
        h0 = np.asarray(initial_momenta_Nms, dtype=np.float64).copy()
        if h0.shape != (n,):
            raise ValueError(f"Expected {n} wheel momenta, got shape {h0.shape}.")
    return WheelClusterState(
        h_wheels_Nms=h0,
        tau_motor_Nm=np.zeros(n, dtype=np.float64),
        torque_saturated=np.zeros(n, dtype=np.bool_),
        momentum_saturated=np.abs(h0) >= cfg.max_momentum_Nms,
    )


def step_reaction_wheels(
    state: WheelClusterState,
    tau_wheel_cmd_Nm: ArrayLike,
    dt_s: float,
    cfg: WheelsConfig,
    *,
    active_mask: ArrayLike | None = None,
) -> tuple[WheelClusterState, FloatArray, FloatArray]:
    """Advance N-wheel cluster by dt_s and return (state, tau_wheel_body_Nm, h_wheel_body_Nms)."""
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}.")

    n = cfg.num_wheels
    axes = wheel_spin_axes(cfg)
    cmd = np.asarray(tau_wheel_cmd_Nm, dtype=np.float64)
    if cmd.shape != (n,):
        raise ValueError(f"Expected {n} wheel torque commands, got shape {cmd.shape}.")

    mask = (
        np.ones(n, dtype=np.bool_)
        if active_mask is None
        else np.asarray(active_mask, dtype=np.bool_)
    )
    if mask.shape != (n,):
        raise ValueError(f"Expected active_mask shape ({n},), got {mask.shape}.")

    # Torque limit saturation (failed wheels yield zero motor torque)
    cmd_masked = np.where(mask, cmd, 0.0)
    torque_sat = np.abs(cmd_masked) > cfg.max_torque_Nm
    cmd_sat = np.clip(cmd_masked, -cfg.max_torque_Nm, cfg.max_torque_Nm)

    # First-order motor lag (exact ZOH exponential update)
    if cfg.motor_tau_s > 0.0:
        alpha = math.exp(-dt_s / cfg.motor_tau_s)
        tau_em = alpha * state.tau_motor_Nm + (1.0 - alpha) * cmd_sat
    else:
        tau_em = cmd_sat
    tau_em = np.where(mask, tau_em, 0.0)

    # Bearing friction opposing wheel speed Omega_i = h_i / I_w
    omega_wheels = state.h_wheels_Nms / cfg.inertia_kgm2
    tau_fric = (
        cfg.friction.coulomb_Nm * np.tanh(omega_wheels / _COULOMB_SMOOTH_RAD_S)
        + cfg.friction.viscous_Nms * omega_wheels
    )

    tau_net = tau_em - tau_fric
    h_unclamped = state.h_wheels_Nms + tau_net * dt_s
    mom_sat = np.abs(h_unclamped) >= cfg.max_momentum_Nms
    h_next = np.clip(h_unclamped, -cfg.max_momentum_Nms, cfg.max_momentum_Nms)
    tau_eff = (h_next - state.h_wheels_Nms) / dt_s

    tau_body_Nm = np.asarray(axes @ tau_eff, dtype=np.float64)
    h_body_Nms = np.asarray(axes @ h_next, dtype=np.float64)

    new_state = WheelClusterState(
        h_wheels_Nms=h_next,
        tau_motor_Nm=tau_em,
        torque_saturated=torque_sat,
        momentum_saturated=mom_sat,
    )
    return new_state, tau_body_Nm, h_body_Nms
