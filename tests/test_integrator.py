"""Unit and convergence tests for adcs_sim.core.integrator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from adcs_sim.core.integrator import renormalize_state_quats, rk4_integrate, rk4_step
from adcs_sim.core.quaternion import (
    axis_angle_to_quat,
    quat_kinematics_rhs,
    quat_multiply,
    quat_normalize,
)


def test_rk4_fourth_order_convergence_linear_ode() -> None:
    """Verify 4th-order convergence O(h^4) on y' = -y, y(0) = 1 over t in [0, 2]."""
    t_end = 2.0
    exact = math.exp(-t_end)
    step_sizes = [0.05, 0.025, 0.0125, 0.00625]
    errors: list[float] = []

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        return -y

    for h in step_sizes:
        n_steps = round(t_end / h)
        _, states = rk4_integrate(rhs, 0.0, [1.0], h, n_steps)
        errors.append(abs(float(states[-1, 0]) - exact))

    # Each step halving should reduce error by ~2^4 = 16
    for i in range(len(errors) - 1):
        ratio = errors[i] / errors[i + 1]
        assert 15.8 < ratio < 16.4

    slope = float(np.polyfit(np.log(step_sizes), np.log(errors), 1)[0])
    assert 3.98 < slope < 4.04


def test_rk4_fourth_order_convergence_harmonic_oscillator() -> None:
    """Verify 4th-order convergence on harmonic oscillator x'' + w^2 x = 0."""
    omega = 2.5
    t_end = 2.0
    exact = np.array([math.cos(omega * t_end), -omega * math.sin(omega * t_end)], dtype=np.float64)
    step_sizes = [0.05, 0.025, 0.0125, 0.00625]
    errors: list[float] = []

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        return np.array([y[1], -(omega**2) * y[0]], dtype=np.float64)

    for h in step_sizes:
        n_steps = round(t_end / h)
        _, states = rk4_integrate(rhs, 0.0, [1.0, 0.0], h, n_steps)
        errors.append(float(np.linalg.norm(states[-1] - exact)))

    slope = float(np.polyfit(np.log(step_sizes), np.log(errors), 1)[0])
    assert 3.95 < slope < 4.05


def test_rk4_quaternion_kinematics_norm_and_accuracy() -> None:
    """Integrate constant-rate quaternion kinematics and compare against analytical solution."""
    q0 = quat_normalize([0.7, -0.3, 0.5, 0.2])
    omega = np.array([0.2, -0.35, 0.15], dtype=np.float64)
    dt = 0.05
    t_end = 100.0
    n_steps = round(t_end / dt)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        return quat_kinematics_rhs(y, omega)

    times, states = rk4_integrate(
        rhs,
        0.0,
        q0,
        dt,
        n_steps,
        post_step=renormalize_state_quats([slice(0, 4)]),
    )

    norms = np.linalg.norm(states, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-14)

    omega_mag = float(np.linalg.norm(omega))
    dq_exact = axis_angle_to_quat(omega, omega_mag * float(times[-1]))
    q_exact = quat_multiply(q0, dq_exact)
    assert abs(float(np.dot(states[-1], q_exact))) == pytest.approx(1.0, abs=1e-9)


def test_integrator_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="dt_s must be positive"):
        rk4_step(lambda _t, y: y, 0.0, [1.0], 0.0)
    with pytest.raises(ValueError, match="n_steps must be non-negative"):
        rk4_integrate(lambda _t, y: y, 0.0, [1.0], 0.1, -1)
    with pytest.raises(ValueError, match="dt_s must be positive"):
        rk4_integrate(lambda _t, y: y, 0.0, [1.0], -0.1, 5)
