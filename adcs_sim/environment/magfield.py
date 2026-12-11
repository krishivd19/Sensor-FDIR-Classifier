"""Geomagnetic field models: Tilted Dipole and IGRF (via ppigrf).

Returns magnetic flux density B in Tesla (SI), in ECEF, ECI, or Body frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np
import ppigrf
from numpy.typing import ArrayLike, NDArray

from adcs_sim.core.frames import dcm_ecef_to_eci, dcm_ned_to_ecef
from adcs_sim.core.quaternion import quat_rotate_vec
from adcs_sim.core.time import datetime_to_jd, ensure_utc

FloatArray = NDArray[np.float64]

_NT_TO_T: float = 1.0e-9
_M_TO_KM: float = 1.0e-3
_RAD_TO_DEG: float = 180.0 / math.pi
_NORM_TOL: float = 1e-6


@dataclass(frozen=True)
class DipoleConstants:
    """IGRF-14 epoch 2025 degree-1 Gauss coefficients (nT) and reference radius (m)."""

    re_igrf_m: float = 6371200.0
    g10_nT: float = -29351.8
    g11_nT: float = -1410.8
    h11_nT: float = 4545.4


def tilted_dipole_ecef_t(
    r_ecef_m: ArrayLike,
    constants: DipoleConstants = DipoleConstants(),
) -> FloatArray:
    """Compute Earth tilted magnetic dipole flux density in ECEF (Tesla)."""
    r = np.asarray(r_ecef_m, dtype=np.float64)
    r_mag = float(np.linalg.norm(r))
    if r_mag <= _NORM_TOL:
        raise ValueError("r_ecef_m must have positive norm.")

    r_hat = r / r_mag
    scale = (constants.re_igrf_m**3) * _NT_TO_T
    m_vec = np.array(
        [constants.g11_nT, constants.h11_nT, constants.g10_nT],
        dtype=np.float64,
    ) * scale
    return np.asarray(
        (3.0 * float(np.dot(m_vec, r_hat)) * r_hat - m_vec) / (r_mag**3),
        dtype=np.float64,
    )


def igrf_ecef_t(
    lat_rad: float,
    lon_rad: float,
    alt_m: float,
    epoch_utc: datetime,
) -> FloatArray:
    """Evaluate IGRF magnetic field in ECEF (Tesla) using ppigrf."""
    utc_naive = ensure_utc(epoch_utc).replace(tzinfo=None)
    lat_deg = lat_rad * _RAD_TO_DEG
    lon_deg = lon_rad * _RAD_TO_DEG
    alt_km = alt_m * _M_TO_KM
    b_e, b_n, b_u = ppigrf.igrf(lon_deg, lat_deg, alt_km, utc_naive)
    b_ned_T = np.array([float(b_n[0]), float(b_e[0]), -float(b_u[0])], dtype=np.float64) * _NT_TO_T
    return np.asarray(dcm_ned_to_ecef(lat_rad, lon_rad) @ b_ned_T, dtype=np.float64)


def magfield_eci_t(
    *,
    model: Literal["dipole", "igrf"],
    r_ecef_m: ArrayLike,
    lat_rad: float,
    lon_rad: float,
    alt_m: float,
    epoch_utc: datetime,
    dipole_constants: DipoleConstants = DipoleConstants(),
) -> FloatArray:
    """Compute Earth magnetic field vector in ECI (J2000) in Tesla."""
    if model == "dipole":
        b_ecef = tilted_dipole_ecef_t(r_ecef_m, dipole_constants)
    elif model == "igrf":
        b_ecef = igrf_ecef_t(lat_rad, lon_rad, alt_m, epoch_utc)
    else:
        raise ValueError(f"Unsupported magnetic field model '{model}'.")

    jd_utc = datetime_to_jd(epoch_utc)
    return np.asarray(dcm_ecef_to_eci(jd_utc) @ b_ecef, dtype=np.float64)


def magfield_body_t(
    q_truth: ArrayLike,
    b_eci_T: ArrayLike,
) -> FloatArray:
    """Rotate ECI magnetic field vector to spacecraft Body frame using truth quaternion."""
    return quat_rotate_vec(q_truth, b_eci_T)


def igrf_ecef_batch_t(
    lats_rad: ArrayLike,
    lons_rad: ArrayLike,
    alts_m: ArrayLike,
    epoch_utc: datetime,
) -> FloatArray:
    """Vectorized IGRF evaluation in ECEF (Tesla) for N grid points in one ppigrf call."""
    lats = np.asarray(lats_rad, dtype=np.float64)
    lons = np.asarray(lons_rad, dtype=np.float64)
    alts = np.asarray(alts_m, dtype=np.float64)
    utc_naive = ensure_utc(epoch_utc).replace(tzinfo=None)
    b_e, b_n, b_u = ppigrf.igrf(
        lons * _RAD_TO_DEG, lats * _RAD_TO_DEG, alts * _M_TO_KM, utc_naive
    )
    be = np.asarray(b_e, dtype=np.float64).ravel()
    bn = np.asarray(b_n, dtype=np.float64).ravel()
    bu = np.asarray(b_u, dtype=np.float64).ravel()
    out = np.empty((lats.size, 3), dtype=np.float64)
    for i in range(lats.size):
        b_ned = np.array([bn[i], be[i], -bu[i]], dtype=np.float64) * _NT_TO_T
        out[i] = dcm_ned_to_ecef(float(lats[i]), float(lons[i])) @ b_ned
    return out
