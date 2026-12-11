"""Fixed-step RK4 ODE integrator with optional quaternion manifold renormalization."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.core.quaternion import quat_normalize

FloatArray = NDArray[np.float64]
RhsFunc = Callable[[float, FloatArray], FloatArray]
PostStepFunc = Callable[[FloatArray], FloatArray]


def renormalize_state_quats(quat_slices: Sequence[slice]) -> PostStepFunc:
    """Return a post-step callback that renormalizes one or more quaternion slices in a state."""

    def _project(state: FloatArray) -> FloatArray:
        projected = np.array(state, dtype=np.float64, copy=True)
        for sl in quat_slices:
            projected[sl] = quat_normalize(projected[sl])
        return projected

    return _project


def rk4_step(
    rhs: RhsFunc,
    t_s: float,
    y: ArrayLike,
    dt_s: float,
    *,
    post_step: PostStepFunc | None = None,
) -> FloatArray:
    """Advance state y from t_s by dt_s using classical 4th-order Runge-Kutta."""
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}.")

    state = np.asarray(y, dtype=np.float64)
    half_dt = 0.5 * dt_s

    k1 = np.asarray(rhs(t_s, state), dtype=np.float64)
    k2 = np.asarray(rhs(t_s + half_dt, state + half_dt * k1), dtype=np.float64)
    k3 = np.asarray(rhs(t_s + half_dt, state + half_dt * k2), dtype=np.float64)
    k4 = np.asarray(rhs(t_s + dt_s, state + dt_s * k3), dtype=np.float64)

    y_next: FloatArray = state + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if post_step is not None:
        y_next = post_step(y_next)
    return y_next


def rk4_integrate(
    rhs: RhsFunc,
    t0_s: float,
    y0: ArrayLike,
    dt_s: float,
    n_steps: int,
    *,
    post_step: PostStepFunc | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Integrate an ODE for n_steps fixed RK4 steps, returning (times_s, states)."""
    if n_steps < 0:
        raise ValueError(f"n_steps must be non-negative, got {n_steps}.")
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}.")

    state0 = np.asarray(y0, dtype=np.float64).copy()
    if post_step is not None:
        state0 = post_step(state0)

    times = t0_s + np.arange(n_steps + 1, dtype=np.float64) * dt_s
    states = np.empty((n_steps + 1, state0.size), dtype=np.float64)
    states[0] = state0

    current = state0
    for idx in range(n_steps):
        t_curr = float(times[idx])
        current = rk4_step(rhs, t_curr, current, dt_s, post_step=post_step)
        states[idx + 1] = current

    return times, states
