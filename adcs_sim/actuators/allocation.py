"""Control torque allocation across N reaction wheels with null-space biasing & failure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.config.schema import WheelsConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

_RANK_TOL: float = 1e-8
_NORM_TOL: float = 1e-12


@dataclass(frozen=True)
class AllocationResult:
    """Allocated wheel motor torque commands and feasibility status."""

    tau_wheel_cmd_Nm: FloatArray
    achieved_bus_torque_Nm: FloatArray
    saturated: bool
    feasible: bool
    full_3axis_authority: bool


def allocate_wheel_torques(
    tau_bus_cmd_Nm: ArrayLike,
    wheel_axes: ArrayLike,
    cfg: WheelsConfig,
    *,
    h_wheels_Nms: ArrayLike | None = None,
    active_mask: ArrayLike | None = None,
) -> AllocationResult:
    """Distribute desired body control torque across active reaction wheels.

    Recall rigid-body dynamics: bus torque from wheels is -A_w @ tau_w,
    so minimum-norm allocation solves A_eff @ tau_w = -tau_bus_cmd_Nm.
    """
    tau_bus = np.asarray(tau_bus_cmd_Nm, dtype=np.float64)
    axes = np.asarray(wheel_axes, dtype=np.float64)
    if tau_bus.shape != (3,):
        raise ValueError(f"Expected tau_bus_cmd_Nm shape (3,), got {tau_bus.shape}.")
    if axes.ndim != 2 or axes.shape[0] != 3:
        raise ValueError(f"Expected wheel_axes shape (3, N), got {axes.shape}.")

    n = axes.shape[1]
    mask = (
        np.ones(n, dtype=np.bool_)
        if active_mask is None
        else np.asarray(active_mask, dtype=np.bool_)
    )
    if mask.shape != (n,):
        raise ValueError(f"Expected active_mask shape ({n},), got {mask.shape}.")

    active_idx = np.flatnonzero(mask)
    tau_full = np.zeros(n, dtype=np.float64)
    if active_idx.size == 0:
        return AllocationResult(
            tau_wheel_cmd_Nm=tau_full,
            achieved_bus_torque_Nm=np.zeros(3, dtype=np.float64),
            saturated=bool(np.linalg.norm(tau_bus) > _NORM_TOL),
            feasible=False,
            full_3axis_authority=False,
        )

    a_eff = axes[:, active_idx]
    svals = np.linalg.svd(a_eff, compute_uv=False)
    rank = int(np.sum(svals > _RANK_TOL))
    full_3axis = rank == 3

    a_pinv = np.linalg.pinv(a_eff)
    tau_eff = np.asarray(a_pinv @ (-tau_bus), dtype=np.float64)

    # Null-space speed/momentum biasing when over-actuated (N_active > rank)
    if active_idx.size > rank and cfg.null_space_gain_1_s > 0.0 and h_wheels_Nms is not None:
        h_vec = np.asarray(h_wheels_Nms, dtype=np.float64)
        h_eff = h_vec[active_idx]
        p_null = np.eye(active_idx.size, dtype=np.float64) - a_pinv @ a_eff

        if cfg.bias_momentum_Nms > 0.0:
            _, _, vh = np.linalg.svd(a_eff, full_matrices=True)
            null_vec = vh[-1]
            max_comp = float(np.max(np.abs(null_vec)))
            h_target = (
                (cfg.bias_momentum_Nms / max_comp) * null_vec
                if max_comp > _NORM_TOL
                else np.zeros_like(h_eff)
            )
        else:
            h_target = np.zeros_like(h_eff)

        tau_null = cfg.null_space_gain_1_s * (p_null @ (h_target - h_eff))
        # Clamp null-space component to remaining torque headroom
        headroom = np.maximum(0.0, cfg.max_torque_Nm - np.abs(tau_eff))
        nz = np.abs(tau_null) > _NORM_TOL
        if bool(np.any(nz)):
            scale = min(1.0, float(np.min(headroom[nz] / np.abs(tau_null[nz]))))
            tau_eff = tau_eff + scale * tau_null

    saturated = bool(np.any(np.abs(tau_eff) > cfg.max_torque_Nm + _NORM_TOL))
    tau_eff_clipped = np.clip(tau_eff, -cfg.max_torque_Nm, cfg.max_torque_Nm)
    tau_full[active_idx] = tau_eff_clipped

    achieved_bus = np.asarray(-(axes @ tau_full), dtype=np.float64)
    feasible = full_3axis and not saturated and bool(
        np.linalg.norm(achieved_bus - tau_bus) <= 1e-6 * max(1.0, float(np.linalg.norm(tau_bus)))
    )
    return AllocationResult(
        tau_wheel_cmd_Nm=tau_full,
        achieved_bus_torque_Nm=achieved_bus,
        saturated=saturated,
        feasible=feasible,
        full_3axis_authority=full_3axis,
    )
