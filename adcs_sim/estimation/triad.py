"""Deterministic TRIAD two-vector attitude determination."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.core.quaternion import dcm_to_quat

FloatArray = NDArray[np.float64]

_NORM_TOL: float = 1e-12


@dataclass(frozen=True)
class TriadResult:
    """Output of deterministic TRIAD attitude determination."""

    q_bi: FloatArray
    dcm_bi: FloatArray
    valid: bool
    separation_deg: float


def _safe_unit(vec: ArrayLike) -> FloatArray | None:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"Expected 3-vector, got shape {arr.shape}.")
    n = float(np.linalg.norm(arr))
    if n <= _NORM_TOL:
        return None
    return arr / n


def triad_attitude(
    v1_body: ArrayLike,
    v2_body: ArrayLike,
    v1_inertial: ArrayLike,
    v2_inertial: ArrayLike,
    *,
    min_collinearity_deg: float = 5.0,
) -> TriadResult:
    """Estimate attitude q_BI (Inertial -> Body) from two non-collinear vector pairs.

    v1 is treated as the primary (higher-accuracy) vector (e.g. Sun sensor).
    """
    b1 = _safe_unit(v1_body)
    b2 = _safe_unit(v2_body)
    r1 = _safe_unit(v1_inertial)
    r2 = _safe_unit(v2_inertial)

    if b1 is None or b2 is None or r1 is None or r2 is None:
        return TriadResult(
            q_bi=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            dcm_bi=np.eye(3, dtype=np.float64),
            valid=False,
            separation_deg=0.0,
        )

    cross_r = np.cross(r1, r2)
    cross_b = np.cross(b1, b2)
    norm_cr = float(np.linalg.norm(cross_r))
    norm_cb = float(np.linalg.norm(cross_b))
    sep_rad = math.asin(min(1.0, norm_cr))
    sep_deg = math.degrees(sep_rad)

    sin_min = math.sin(math.radians(min_collinearity_deg))
    if norm_cr <= sin_min or norm_cb <= sin_min:
        return TriadResult(
            q_bi=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            dcm_bi=np.eye(3, dtype=np.float64),
            valid=False,
            separation_deg=sep_deg,
        )

    t2_i = cross_r / norm_cr
    t3_i = np.cross(r1, t2_i)
    t_i = np.column_stack((r1, t2_i, t3_i))

    t2_b = cross_b / norm_cb
    t3_b = np.cross(b1, t2_b)
    t_b = np.column_stack((b1, t2_b, t3_b))

    dcm_bi = np.asarray(t_b @ t_i.T, dtype=np.float64)
    q_bi = dcm_to_quat(dcm_bi)
    return TriadResult(q_bi=q_bi, dcm_bi=dcm_bi, valid=True, separation_deg=sep_deg)
