"""Unit and property tests for adcs_sim.core.quaternion."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from adcs_sim.core.quaternion import (
    axis_angle_to_quat,
    dcm_to_quat,
    euler_zyx_to_quat,
    quat_canonicalize,
    quat_conjugate,
    quat_error,
    quat_kinematics_rhs,
    quat_multiply,
    quat_normalize,
    quat_rotate_vec,
    quat_rotate_vec_inv,
    quat_to_axis_angle,
    quat_to_dcm,
    quat_to_euler_zyx,
)


def _nonzero_quats() -> st.SearchStrategy[np.ndarray]:
    return (
        st.lists(
            st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            min_size=4,
            max_size=4,
        )
        .filter(lambda vals: sum(x * x for x in vals) > 1e-6)
        .map(lambda vals: np.array(vals, dtype=np.float64))
    )


def _unit_quats() -> st.SearchStrategy[np.ndarray]:
    return _nonzero_quats().map(quat_normalize)


def _vectors3() -> st.SearchStrategy[np.ndarray]:
    return st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=3,
    ).map(lambda vals: np.array(vals, dtype=np.float64))


def test_identity_and_conjugate() -> None:
    q = quat_normalize([2.0, -1.0, 0.5, 3.0])
    prod = quat_multiply(q, quat_conjugate(q))
    np.testing.assert_allclose(prod, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-14)


def test_normalize_rejects_zero() -> None:
    with pytest.raises(ValueError, match="near-zero"):
        quat_normalize([0.0, 0.0, 0.0, 0.0])


def test_analytical_90deg_rotations_inertial_to_body() -> None:
    # +90 deg about +Z: body +X aligns with inertial +Y, so v_I=[1,0,0] -> v_B=[0,-1,0]
    qz = axis_angle_to_quat([0.0, 0.0, 1.0], math.pi / 2.0)
    np.testing.assert_allclose(quat_rotate_vec(qz, [1.0, 0.0, 0.0]), [0.0, -1.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(quat_rotate_vec(qz, [0.0, 1.0, 0.0]), [1.0, 0.0, 0.0], atol=1e-14)

    # +90 deg about +X: v_I=[0,1,0] -> v_B=[0,0,-1]
    qx = axis_angle_to_quat([1.0, 0.0, 0.0], math.pi / 2.0)
    np.testing.assert_allclose(quat_rotate_vec(qx, [0.0, 1.0, 0.0]), [0.0, 0.0, -1.0], atol=1e-14)

    # +90 deg about +Y: v_I=[0,0,1] -> v_B=[-1,0,0]
    qy = axis_angle_to_quat([0.0, 1.0, 0.0], math.pi / 2.0)
    np.testing.assert_allclose(quat_rotate_vec(qy, [0.0, 0.0, 1.0]), [-1.0, 0.0, 0.0], atol=1e-14)


@pytest.mark.parametrize(
    "axis,angle",
    [
        ([1.0, 0.0, 0.0], 0.0),
        ([1.0, 0.0, 0.0], math.pi),
        ([0.0, 1.0, 0.0], math.pi),
        ([0.0, 0.0, 1.0], math.pi),
        ([1.0, 2.0, -3.0], 1.234),
        ([-0.5, 0.7, 0.1], 2.95),
    ],
)
def test_quat_dcm_and_axis_angle_round_trips(axis: list[float], angle: float) -> None:
    q = axis_angle_to_quat(axis, angle)
    dcm = quat_to_dcm(q)
    q_back = dcm_to_quat(dcm)
    assert abs(float(np.dot(quat_canonicalize(q), q_back))) == pytest.approx(1.0, abs=1e-13)
    np.testing.assert_allclose(quat_to_dcm(q_back), dcm, atol=1e-13)

    ax_back, ang_back = quat_to_axis_angle(q)
    assert ang_back == pytest.approx(angle, abs=1e-13)
    if angle > 1e-6 and abs(angle - math.pi) > 1e-6:
        unit_ax = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
        np.testing.assert_allclose(ax_back, unit_ax, atol=1e-13)


@pytest.mark.parametrize(
    "yaw,pitch,roll",
    [
        (0.0, 0.0, 0.0),
        (0.7, -0.4, 1.1),
        (-2.5, 0.9, -1.8),
        (0.4, math.pi / 2.0, 0.0),
        (-1.1, -math.pi / 2.0, 0.0),
    ],
)
def test_euler_zyx_round_trip(yaw: float, pitch: float, roll: float) -> None:
    q = euler_zyx_to_quat(yaw, pitch, roll)
    yaw_b, pitch_b, roll_b = quat_to_euler_zyx(q)
    q_b = euler_zyx_to_quat(yaw_b, pitch_b, roll_b)
    np.testing.assert_allclose(quat_to_dcm(q), quat_to_dcm(q_b), atol=1e-12)


def test_composition_matches_dcm_multiplication() -> None:
    q_ba = euler_zyx_to_quat(0.5, -0.3, 0.8)
    q_cb = euler_zyx_to_quat(-1.1, 0.6, -0.2)
    q_ca = quat_multiply(q_ba, q_cb)
    c_ca_from_q = quat_to_dcm(q_ca)
    c_ca_from_dcm = quat_to_dcm(q_cb) @ quat_to_dcm(q_ba)
    np.testing.assert_allclose(c_ca_from_q, c_ca_from_dcm, atol=1e-13)


def test_error_quaternion_shortest_path_and_sign() -> None:
    q_ref = euler_zyx_to_quat(0.3, -0.2, 0.1)
    dq = axis_angle_to_quat([0.0, 0.0, 1.0], 0.02)
    q_body = quat_multiply(q_ref, dq)

    qe_pos = quat_error(q_body, q_ref)
    qe_neg = quat_error(-q_body, q_ref)
    assert qe_pos[0] >= 0.0
    assert qe_neg[0] >= 0.0
    np.testing.assert_allclose(qe_pos, qe_neg, atol=1e-14)
    np.testing.assert_allclose(qe_pos[1:], [0.0, 0.0, math.sin(0.01)], atol=1e-14)


def test_kinematics_rhs_matches_derivative() -> None:
    omega = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    t = 0.25
    ang = float(np.linalg.norm(omega)) * t
    q = axis_angle_to_quat(omega, ang)
    q_dot = quat_kinematics_rhs(q, omega)
    eps = 1e-7
    q_plus = axis_angle_to_quat(omega, float(np.linalg.norm(omega)) * (t + eps))
    q_minus = axis_angle_to_quat(omega, float(np.linalg.norm(omega)) * (t - eps))
    fd = (q_plus - q_minus) / (2.0 * eps)
    np.testing.assert_allclose(q_dot, fd, atol=1e-9)


@given(q_raw=_nonzero_quats())
@settings(max_examples=100)
def test_prop_normalize_and_so3(q_raw: np.ndarray) -> None:
    q = quat_normalize(q_raw)
    assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-13
    dcm = quat_to_dcm(q)
    np.testing.assert_allclose(dcm.T @ dcm, np.eye(3), atol=1e-12)
    assert float(np.linalg.det(dcm)) == pytest.approx(1.0, abs=1e-12)


@given(q=_unit_quats(), u=_vectors3(), v=_vectors3())
@settings(max_examples=100)
def test_prop_rotation_isometry_and_dcm_equivalence(
    q: np.ndarray, u: np.ndarray, v: np.ndarray
) -> None:
    u_b = quat_rotate_vec(q, u)
    v_b = quat_rotate_vec(q, v)
    dcm = quat_to_dcm(q)
    np.testing.assert_allclose(u_b, dcm @ u, atol=1e-11)
    np.testing.assert_allclose(quat_rotate_vec_inv(q, u_b), u, atol=1e-11)
    assert float(np.linalg.norm(u_b)) == pytest.approx(
        float(np.linalg.norm(u)), rel=1e-12, abs=1e-12
    )
    assert float(np.dot(u_b, v_b)) == pytest.approx(float(np.dot(u, v)), rel=1e-11, abs=1e-11)


@given(p=_unit_quats(), q=_unit_quats(), r=_unit_quats())
@settings(max_examples=100)
def test_prop_associativity_and_dcm_roundtrip(
    p: np.ndarray, q: np.ndarray, r: np.ndarray
) -> None:
    lhs = quat_multiply(quat_multiply(p, q), r)
    rhs = quat_multiply(p, quat_multiply(q, r))
    np.testing.assert_allclose(lhs, rhs, atol=1e-13)

    q_rt = dcm_to_quat(quat_to_dcm(p))
    assert abs(float(np.dot(p, q_rt))) == pytest.approx(1.0, abs=1e-12)
