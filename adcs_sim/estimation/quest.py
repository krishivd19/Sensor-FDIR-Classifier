"""Weighted multi-vector attitude determination: Davenport q-method and QUEST."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.core.quaternion import quat_canonicalize

FloatArray = NDArray[np.float64]

_NORM_TOL: float = 1e-12
_SINGULAR_TOL: float = 1e-10
_NEWTON_MAX_ITER: int = 8
_NEWTON_TOL: float = 1e-13


@dataclass(frozen=True)
class WahbaResult:
    """Output of Davenport q-method or QUEST attitude solver."""

    q_bi: FloatArray
    lambda_max: float
    valid: bool


def _build_k_matrix(
    body_vecs: Sequence[ArrayLike],
    inertial_vecs: Sequence[ArrayLike],
    weights: Sequence[float],
) -> tuple[FloatArray, FloatArray, FloatArray, float, float] | None:
    if len(body_vecs) != len(inertial_vecs) or len(body_vecs) != len(weights):
        raise ValueError("body_vecs, inertial_vecs, and weights must have equal length.")
    if len(body_vecs) < 2:
        return None

    b_mat = np.zeros((3, 3), dtype=np.float64)
    w_sum = 0.0
    for b_raw, r_raw, w_val in zip(body_vecs, inertial_vecs, weights, strict=True):
        if w_val <= 0.0:
            continue
        b = np.asarray(b_raw, dtype=np.float64)
        r = np.asarray(r_raw, dtype=np.float64)
        bn = float(np.linalg.norm(b))
        rn = float(np.linalg.norm(r))
        if bn <= _NORM_TOL or rn <= _NORM_TOL:
            continue
        b_u = b / bn
        r_u = r / rn
        b_mat += float(w_val) * np.outer(b_u, r_u)
        w_sum += float(w_val)

    if w_sum <= 0.0:
        return None

    s_mat = b_mat + b_mat.T
    sigma = float(np.trace(b_mat))
    # For C_BI(q) = (w^2 - |v|^2)I + 2vv^T - 2w[v]_x, z = sum w_k (b_k x r_k)
    z_vec = np.array(
        [
            b_mat[1, 2] - b_mat[2, 1],
            b_mat[2, 0] - b_mat[0, 2],
            b_mat[0, 1] - b_mat[1, 0],
        ],
        dtype=np.float64,
    )

    k_mat = np.zeros((4, 4), dtype=np.float64)
    k_mat[0, 0] = sigma
    k_mat[0, 1:] = z_vec
    k_mat[1:, 0] = z_vec
    k_mat[1:, 1:] = s_mat - sigma * np.eye(3, dtype=np.float64)
    return k_mat, s_mat, z_vec, sigma, w_sum


def davenport_q_method(
    body_vecs: Sequence[ArrayLike],
    inertial_vecs: Sequence[ArrayLike],
    weights: Sequence[float],
) -> WahbaResult:
    """Solve Wahba's problem exactly via largest eigenvector of Davenport's K-matrix."""
    built = _build_k_matrix(body_vecs, inertial_vecs, weights)
    if built is None:
        return WahbaResult(
            q_bi=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            lambda_max=0.0,
            valid=False,
        )
    k_mat, _, _, _, _ = built
    eigvals, eigvecs = np.linalg.eigh(k_mat)
    # Check non-degeneracy: second-largest eigenvalue shouldn't coincide (collinear vectors)
    if float(eigvals[-1] - eigvals[-2]) <= _SINGULAR_TOL:
        return WahbaResult(
            q_bi=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            lambda_max=float(eigvals[-1]),
            valid=False,
        )
    q_bi = quat_canonicalize(eigvecs[:, -1])
    return WahbaResult(q_bi=q_bi, lambda_max=float(eigvals[-1]), valid=True)


def quest_attitude(
    body_vecs: Sequence[ArrayLike],
    inertial_vecs: Sequence[ArrayLike],
    weights: Sequence[float],
) -> WahbaResult:
    """Solve Wahba's problem using Shuster's QUEST (with Davenport fallback at 180 deg)."""
    built = _build_k_matrix(body_vecs, inertial_vecs, weights)
    if built is None:
        return WahbaResult(
            q_bi=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            lambda_max=0.0,
            valid=False,
        )
    k_mat, s_mat, z_vec, sigma, w_sum = built

    # Characteristic equation coefficients for K (Markley & Crassidis Eq. 5.18-5.22)
    adj_s = np.array(
        [
            [
                s_mat[1, 1] * s_mat[2, 2] - s_mat[1, 2] * s_mat[2, 1],
                s_mat[1, 2] * s_mat[2, 0] - s_mat[1, 0] * s_mat[2, 2],
                s_mat[1, 0] * s_mat[2, 1] - s_mat[1, 1] * s_mat[2, 0],
            ],
            [
                s_mat[2, 1] * s_mat[0, 2] - s_mat[2, 2] * s_mat[0, 1],
                s_mat[2, 2] * s_mat[0, 0] - s_mat[2, 0] * s_mat[0, 2],
                s_mat[2, 0] * s_mat[0, 1] - s_mat[2, 1] * s_mat[0, 0],
            ],
            [
                s_mat[0, 1] * s_mat[1, 2] - s_mat[0, 2] * s_mat[1, 1],
                s_mat[0, 2] * s_mat[1, 0] - s_mat[0, 0] * s_mat[1, 2],
                s_mat[0, 0] * s_mat[1, 1] - s_mat[0, 1] * s_mat[1, 0],
            ],
        ],
        dtype=np.float64,
    )
    kappa = float(np.trace(adj_s))
    delta = float(np.linalg.det(s_mat))
    a_coef = sigma * sigma - kappa
    b_coef = sigma * sigma + float(np.dot(z_vec, z_vec))
    c_coef = delta + float(z_vec @ s_mat @ z_vec)
    d_coef = float(z_vec @ (s_mat @ s_mat) @ z_vec)

    lam = w_sum
    for _ in range(_NEWTON_MAX_ITER):
        f_val = (
            lam**4
            - (a_coef + b_coef) * (lam**2)
            - c_coef * lam
            + (a_coef * b_coef + c_coef * sigma - d_coef)
        )
        df_val = 4.0 * (lam**3) - 2.0 * (a_coef + b_coef) * lam - c_coef
        if abs(df_val) <= _SINGULAR_TOL:
            break
        step = f_val / df_val
        lam -= step
        if abs(step) <= _NEWTON_TOL:
            break

    mat = (lam + sigma) * np.eye(3, dtype=np.float64) - s_mat
    if abs(float(np.linalg.det(mat))) <= _SINGULAR_TOL:
        # Near 180-deg singularity or collinear vectors: exact eigen-decomposition fallback
        return davenport_q_method(body_vecs, inertial_vecs, weights)

    # Check collinearity via Davenport eigenvalues before returning
    eigvals = np.linalg.eigvalsh(k_mat)
    if float(eigvals[-1] - eigvals[-2]) <= _SINGULAR_TOL:
        return WahbaResult(
            q_bi=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            lambda_max=float(eigvals[-1]),
            valid=False,
        )

    gibbs = np.linalg.solve(mat, z_vec)
    q_bi = quat_canonicalize(np.concatenate([[1.0], gibbs]).astype(np.float64))
    return WahbaResult(q_bi=q_bi, lambda_max=lam, valid=True)
