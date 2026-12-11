"""Rigid-body rotational dynamics with internal reaction wheels.

Equations (in Body frame, total inertia J includes wheels):
    q_dot   = 0.5 * q (x) [0, omega]
    J*w_dot = -omega x (J*omega + h_w) - tau_w + tau_mtq + tau_dist
    h_w_dot = tau_w

Where tau_w is the net torque exerted on the reaction wheels (reaction -tau_w on bus),
and h_w is the total wheel angular momentum vector expressed in the Body frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.core.integrator import renormalize_state_quats, rk4_integrate, rk4_step
from adcs_sim.core.quaternion import (
    quat_kinematics_rhs,
    quat_normalize,
    quat_rotate_vec_inv,
)

FloatArray = NDArray[np.float64]

_STATE_DIM: int = 10
_Q_SLICE: slice = slice(0, 4)
_W_SLICE: slice = slice(4, 7)
_H_SLICE: slice = slice(7, 10)
_SYMMETRY_ATOL: float = 1e-10
_ZERO_VEC3: FloatArray = np.zeros(3, dtype=np.float64)


@dataclass(frozen=True)
class RigidBodyParams:
    """Validated spacecraft inertia parameters (including wheel assembly)."""

    inertia_kgm2: FloatArray
    inertia_inv_kgm2: FloatArray

    @classmethod
    def from_inertia(cls, inertia_kgm2: ArrayLike) -> RigidBodyParams:
        """Construct validated RigidBodyParams from a 3x3 SPD inertia tensor."""
        j = np.asarray(inertia_kgm2, dtype=np.float64)
        if j.shape != (3, 3):
            raise ValueError(f"Expected 3x3 inertia matrix, got {j.shape}.")
        if not np.allclose(j, j.T, atol=_SYMMETRY_ATOL, rtol=0.0):
            raise ValueError("Inertia tensor must be symmetric.")
        sym = 0.5 * (j + j.T)
        eigvals = np.linalg.eigvalsh(sym)
        if np.any(eigvals <= 0.0):
            raise ValueError("Inertia tensor must be positive definite.")
        j_inv = np.linalg.inv(sym)
        return cls(inertia_kgm2=sym, inertia_inv_kgm2=j_inv)


def pack_state(q: ArrayLike, omega_rad_s: ArrayLike, h_wheel_Nms: ArrayLike) -> FloatArray:
    """Pack [q(4), omega(3), h_w(3)] into a 10-element state vector."""
    qa = quat_normalize(q)
    omega = np.asarray(omega_rad_s, dtype=np.float64)
    h_w = np.asarray(h_wheel_Nms, dtype=np.float64)
    if omega.shape != (3,) or h_w.shape != (3,):
        raise ValueError("omega_rad_s and h_wheel_Nms must both have shape (3,).")
    return np.concatenate([qa, omega, h_w]).astype(np.float64)


def unpack_state(state: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Unpack 10-element state vector into (q, omega_rad_s, h_wheel_Nms)."""
    arr = np.asarray(state, dtype=np.float64)
    if arr.shape != (_STATE_DIM,):
        raise ValueError(f"Expected state vector of shape ({_STATE_DIM},), got {arr.shape}.")
    return (
        np.array(arr[_Q_SLICE], dtype=np.float64, copy=True),
        np.array(arr[_W_SLICE], dtype=np.float64, copy=True),
        np.array(arr[_H_SLICE], dtype=np.float64, copy=True),
    )


def rigid_body_rhs(
    _t_s: float,
    state: FloatArray,
    params: RigidBodyParams,
    tau_wheel_Nm: ArrayLike | None = None,
    tau_mtq_Nm: ArrayLike | None = None,
    tau_dist_Nm: ArrayLike | None = None,
) -> FloatArray:
    """Compute time derivative [q_dot, omega_dot, h_w_dot] of the rigid-body + wheel plant."""
    q, omega, h_w = unpack_state(state)

    tau_w = _ZERO_VEC3 if tau_wheel_Nm is None else np.asarray(tau_wheel_Nm, dtype=np.float64)
    tau_m = _ZERO_VEC3 if tau_mtq_Nm is None else np.asarray(tau_mtq_Nm, dtype=np.float64)
    tau_d = _ZERO_VEC3 if tau_dist_Nm is None else np.asarray(tau_dist_Nm, dtype=np.float64)

    q_dot = quat_kinematics_rhs(q, omega)
    h_total_body = params.inertia_kgm2 @ omega + h_w
    gyroscopic = np.cross(omega, h_total_body)
    net_bus_torque = -gyroscopic - tau_w + tau_m + tau_d
    omega_dot = params.inertia_inv_kgm2 @ net_bus_torque
    h_w_dot = tau_w

    return np.concatenate([q_dot, omega_dot, h_w_dot]).astype(np.float64)


def step_rigid_body(
    t_s: float,
    state: ArrayLike,
    dt_s: float,
    params: RigidBodyParams,
    *,
    tau_wheel_Nm: ArrayLike | None = None,
    tau_mtq_Nm: ArrayLike | None = None,
    tau_dist_Nm: ArrayLike | None = None,
) -> FloatArray:
    """Advance rigid-body + wheel state by one fixed RK4 step with quaternion normalization."""
    return rk4_step(
        lambda t, y: rigid_body_rhs(t, y, params, tau_wheel_Nm, tau_mtq_Nm, tau_dist_Nm),
        t_s,
        state,
        dt_s,
        post_step=renormalize_state_quats([_Q_SLICE]),
    )


def integrate_rigid_body(
    t0_s: float,
    state0: ArrayLike,
    dt_s: float,
    n_steps: int,
    params: RigidBodyParams,
    *,
    tau_wheel_Nm: ArrayLike | None = None,
    tau_mtq_Nm: ArrayLike | None = None,
    tau_dist_Nm: ArrayLike | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Integrate rigid-body + wheel dynamics under constant torques for n_steps."""
    return rk4_integrate(
        lambda t, y: rigid_body_rhs(t, y, params, tau_wheel_Nm, tau_mtq_Nm, tau_dist_Nm),
        t0_s,
        state0,
        dt_s,
        n_steps,
        post_step=renormalize_state_quats([_Q_SLICE]),
    )


def angular_momentum_body(
    omega_rad_s: ArrayLike, h_wheel_Nms: ArrayLike, params: RigidBodyParams
) -> FloatArray:
    """Return total angular momentum H_B = J*omega + h_w in the Body frame (N*m*s)."""
    omega = np.asarray(omega_rad_s, dtype=np.float64)
    h_w = np.asarray(h_wheel_Nms, dtype=np.float64)
    return np.asarray(params.inertia_kgm2 @ omega + h_w, dtype=np.float64)


def angular_momentum_inertial(
    q: ArrayLike, omega_rad_s: ArrayLike, h_wheel_Nms: ArrayLike, params: RigidBodyParams
) -> FloatArray:
    """Return total inertial angular momentum H_I = C_IB(q) * (J*omega + h_w) (N*m*s)."""
    h_body = angular_momentum_body(omega_rad_s, h_wheel_Nms, params)
    return quat_rotate_vec_inv(q, h_body)


def rotational_kinetic_energy_j(omega_rad_s: ArrayLike, params: RigidBodyParams) -> float:
    """Return spacecraft body rotational kinetic energy T = 0.5 * omega^T J omega (Joules)."""
    omega = np.asarray(omega_rad_s, dtype=np.float64)
    return 0.5 * float(omega @ (params.inertia_kgm2 @ omega))
