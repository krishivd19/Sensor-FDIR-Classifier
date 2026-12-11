"""Unit and physics-conservation tests for adcs_sim.dynamics.rigid_body."""

from __future__ import annotations

import numpy as np
import pytest

from adcs_sim.core.quaternion import quat_normalize
from adcs_sim.core.types import Estimate, TruthState
from adcs_sim.dynamics.rigid_body import (
    RigidBodyParams,
    angular_momentum_inertial,
    integrate_rigid_body,
    pack_state,
    rotational_kinetic_energy_j,
    step_rigid_body,
    unpack_state,
)


def test_truth_and_estimate_are_structurally_separate() -> None:
    assert not issubclass(TruthState, Estimate)
    assert not issubclass(Estimate, TruthState)


def test_torque_free_no_wheels_conservation_1000s() -> None:
    """|H_I|, vector H_I, and rotational kinetic energy conserved to < 1e-9 over 1000 s."""
    inertia = np.array(
        [
            [0.015, 0.001, -0.0005],
            [0.001, 0.032, 0.0008],
            [-0.0005, 0.0008, 0.041],
        ],
        dtype=np.float64,
    )
    params = RigidBodyParams.from_inertia(inertia)
    q0 = quat_normalize([0.8, -0.2, 0.4, 0.3])
    omega0 = np.array([0.12, -0.25, 0.18], dtype=np.float64)
    h0 = np.zeros(3, dtype=np.float64)
    y0 = pack_state(q0, omega0, h0)

    dt_s = 0.05
    duration_s = 1000.0
    n_steps = round(duration_s / dt_s)
    _, states = integrate_rigid_body(0.0, y0, dt_s, n_steps, params)

    h_i0 = angular_momentum_inertial(q0, omega0, h0, params)
    h_i0_norm = float(np.linalg.norm(h_i0))
    t0 = rotational_kinetic_energy_j(omega0, params)

    max_h_rel_err = 0.0
    max_t_rel_err = 0.0
    for row in states[::20]:
        q, w, hw = unpack_state(row)
        h_i = angular_momentum_inertial(q, w, hw, params)
        h_rel = abs(float(np.linalg.norm(h_i)) - h_i0_norm) / h_i0_norm
        t_rel = abs(rotational_kinetic_energy_j(w, params) - t0) / t0
        max_h_rel_err = max(max_h_rel_err, h_rel)
        max_t_rel_err = max(max_t_rel_err, t_rel)
        assert float(np.linalg.norm(h_i - h_i0)) / h_i0_norm < 1e-9

    assert max_h_rel_err < 1e-9
    assert max_t_rel_err < 1e-9


def test_torque_free_with_constant_and_spinning_wheels_conservation() -> None:
    """Total inertial angular momentum conserved with constant h_w and during internal torque."""
    params = RigidBodyParams.from_inertia(np.diag([0.02, 0.03, 0.04]))
    q0 = quat_normalize([0.5, 0.5, -0.5, 0.5])
    omega0 = np.array([0.08, -0.11, 0.06], dtype=np.float64)
    hw0 = np.array([0.004, -0.007, 0.005], dtype=np.float64)
    y0 = pack_state(q0, omega0, hw0)

    # Constant h_w over 1000 s
    dt_s = 0.05
    _, states = integrate_rigid_body(0.0, y0, dt_s, round(1000.0 / dt_s), params)
    h_i0 = angular_momentum_inertial(q0, omega0, hw0, params)
    h_i0_norm = float(np.linalg.norm(h_i0))

    max_rel_err = 0.0
    for row in states[::20]:
        q, w, hw = unpack_state(row)
        h_i = angular_momentum_inertial(q, w, hw, params)
        max_rel_err = max(max_rel_err, float(np.linalg.norm(h_i - h_i0)) / h_i0_norm)
    assert max_rel_err < 1e-9

    # Internal wheel torque tau_w != 0: total H_I still conserved while h_w changes
    tau_w = np.array([1.0e-4, -2.0e-4, 5.0e-5], dtype=np.float64)
    state = y0
    for step in range(400):
        state = step_rigid_body(step * dt_s, state, dt_s, params, tau_wheel_Nm=tau_w)
    q_end, w_end, hw_end = unpack_state(state)
    np.testing.assert_allclose(hw_end, hw0 + tau_w * (400 * dt_s), atol=1e-12)
    h_i_end = angular_momentum_inertial(q_end, w_end, hw_end, params)
    assert float(np.linalg.norm(h_i_end - h_i0)) / h_i0_norm < 1e-9


def test_dzhanibekov_intermediate_axis_flip_and_extreme_axis_stability() -> None:
    """Intermediate axis flips sign repeatedly; min and max principal axes stay stable."""
    # Principal moments I1 < I2 < I3 satisfying I1 + I2 > I3
    params = RigidBodyParams.from_inertia(np.diag([0.012, 0.030, 0.038]))
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hw0 = np.zeros(3, dtype=np.float64)
    dt_s = 0.02

    # 1. Intermediate axis (y): slight perturbation on x triggers repeated flips
    y_mid0 = pack_state(q0, [1.0e-3, 2.0, 0.0], hw0)
    _, states_mid = integrate_rigid_body(0.0, y_mid0, dt_s, round(60.0 / dt_s), params)
    wy = states_mid[:, 5]
    assert float(np.min(wy)) < -1.8
    assert float(np.max(wy)) > 1.8
    # Sign flips at least twice
    sign_changes = int(np.sum(np.diff(np.signbit(wy)) != 0))
    assert sign_changes >= 2

    # 2. Min axis (x): stable under perturbation
    y_min0 = pack_state(q0, [2.0, 0.02, 0.0], hw0)
    _, states_min = integrate_rigid_body(0.0, y_min0, dt_s, round(100.0 / dt_s), params)
    assert float(np.min(states_min[:, 4])) > 1.99

    # 3. Max axis (z): stable under perturbation
    y_max0 = pack_state(q0, [0.0, 0.02, 2.0], hw0)
    _, states_max = integrate_rigid_body(0.0, y_max0, dt_s, round(100.0 / dt_s), params)
    assert float(np.min(states_max[:, 6])) > 1.99


def test_rigid_body_validation_errors() -> None:
    with pytest.raises(ValueError, match="3x3"):
        RigidBodyParams.from_inertia(np.eye(2))
    with pytest.raises(ValueError, match="symmetric"):
        RigidBodyParams.from_inertia([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="positive definite"):
        RigidBodyParams.from_inertia(np.diag([1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="shape"):
        unpack_state(np.zeros(9))
    with pytest.raises(ValueError, match="shape"):
        pack_state([1.0, 0.0, 0.0, 0.0], [0.0, 0.0], [0.0, 0.0, 0.0])
