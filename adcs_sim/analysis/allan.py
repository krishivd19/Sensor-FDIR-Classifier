"""Overlapping Allan deviation and ARW/RRW parameter estimation for gyroscope validation."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

_RAD_TO_DEG: float = 180.0 / math.pi
_SEC_PER_HOUR: float = 3600.0
_SQRT_SEC_PER_HOUR: float = 60.0


def compute_overlapping_allan_deviation(
    rates_rad_s: ArrayLike,
    dt_s: float,
    max_clusters: int = 40,
) -> tuple[FloatArray, FloatArray]:
    """Compute overlapping Allan deviation sigma_A(tau) in rad/s for a 1D rate series."""
    y = np.asarray(rates_rad_s, dtype=np.float64)
    if y.ndim != 1 or y.size < 16:
        raise ValueError("rates_rad_s must be a 1D array with at least 16 samples.")
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}.")

    n = y.size
    theta = np.concatenate([[0.0], np.cumsum(y) * dt_s])

    max_m = max(2, n // 4)
    m_candidates = np.unique(
        np.round(np.geomspace(1, max_m, num=min(max_clusters, max_m))).astype(int)
    )

    taus: list[float] = []
    adevs: list[float] = []
    for m_np in m_candidates:
        m = int(m_np)
        if n - 2 * m <= 0:
            continue
        tau = m * dt_s
        diff2 = theta[2 * m :] - 2.0 * theta[m:-m] + theta[: -2 * m]
        avar = float(np.mean(diff2 * diff2)) / (2.0 * tau * tau)
        taus.append(tau)
        adevs.append(math.sqrt(max(0.0, avar)))

    return np.asarray(taus, dtype=np.float64), np.asarray(adevs, dtype=np.float64)


def estimate_arw_rrw(
    taus_s: ArrayLike,
    adev_rad_s: ArrayLike,
) -> tuple[float, float]:
    """Recover (arw_deg_rt_h, rrw_deg_h_rt_h) via weighted fit to sigma_A^2 = c_{-1}/tau + c_1*tau."""  # noqa: E501
    taus = np.asarray(taus_s, dtype=np.float64)
    adev = np.asarray(adev_rad_s, dtype=np.float64)
    if taus.shape != adev.shape or taus.size < 4:
        raise ValueError("taus_s and adev_rad_s must match and have at least 4 points.")

    avar = adev * adev
    valid = avar > 0.0
    taus_v = taus[valid]
    avar_v = avar[valid]

    # Normalize each row by avar_v so relative error is fitted uniformly across decades
    design = np.column_stack([1.0 / (taus_v * avar_v), taus_v / avar_v])
    rhs = np.ones_like(avar_v)
    coeffs, _, _, _ = np.linalg.lstsq(design, rhs, rcond=None)
    c_arw = max(0.0, float(coeffs[0]))
    c_rrw = max(0.0, float(coeffs[1]))

    sigma_arw_si = math.sqrt(c_arw)
    sigma_rrw_si = math.sqrt(3.0 * c_rrw)

    arw_deg_rt_h = sigma_arw_si * _RAD_TO_DEG * _SQRT_SEC_PER_HOUR
    rrw_deg_h_rt_h = sigma_rrw_si * _RAD_TO_DEG * _SEC_PER_HOUR * _SQRT_SEC_PER_HOUR
    return arw_deg_rt_h, rrw_deg_h_rt_h
