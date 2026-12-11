"""Low-precision solar ephemeris (Vallado Alg. 29 / Meeus) and beta-angle helper."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.core.time import julian_centuries_j2000

FloatArray = NDArray[np.float64]

_AU_M: float = 149597870700.0
_DEG_TO_RAD: float = math.pi / 180.0
_NORM_TOL: float = 1e-12


@dataclass(frozen=True)
class SunState:
    """Solar position and direction in ECI (J2000)."""

    r_sun_eci_m: FloatArray
    sun_unit_eci: FloatArray
    distance_au: float


def sun_position_eci(jd_utc: float, au_m: float = _AU_M) -> SunState:
    """Compute Sun ECI position (m) and unit vector using Vallado low-precision ephemeris."""
    t_ut1 = julian_centuries_j2000(jd_utc)

    mean_lon_deg = (280.460 + 36000.771 * t_ut1) % 360.0
    mean_anom_rad = math.radians((357.5291092 + 35999.05034 * t_ut1) % 360.0)

    ecliptic_lon_rad = math.radians(
        mean_lon_deg
        + 1.914666471 * math.sin(mean_anom_rad)
        + 0.019994643 * math.sin(2.0 * mean_anom_rad)
    )
    r_au = (
        1.000140612
        - 0.016708617 * math.cos(mean_anom_rad)
        - 0.000139589 * math.cos(2.0 * mean_anom_rad)
    )
    obliquity_rad = math.radians(23.439291 - 0.0130042 * t_ut1)

    sun_unit = np.array(
        [
            math.cos(ecliptic_lon_rad),
            math.cos(obliquity_rad) * math.sin(ecliptic_lon_rad),
            math.sin(obliquity_rad) * math.sin(ecliptic_lon_rad),
        ],
        dtype=np.float64,
    )
    sun_unit /= float(np.linalg.norm(sun_unit))
    r_sun_m = sun_unit * (r_au * au_m)
    return SunState(r_sun_eci_m=r_sun_m, sun_unit_eci=sun_unit, distance_au=r_au)


def orbit_beta_angle_rad(
    r_eci_m: ArrayLike, v_eci_m_s: ArrayLike, sun_unit_eci: ArrayLike
) -> float:
    """Compute solar beta angle (rad) between orbital plane and Sun vector."""
    h = np.cross(np.asarray(r_eci_m, dtype=np.float64), np.asarray(v_eci_m_s, dtype=np.float64))
    h_norm = float(np.linalg.norm(h))
    if h_norm <= _NORM_TOL:
        raise ValueError("Orbital angular momentum norm must be positive.")
    s = np.asarray(sun_unit_eci, dtype=np.float64)
    s_norm = float(np.linalg.norm(s))
    if s_norm <= _NORM_TOL:
        raise ValueError("Sun direction vector must be non-zero.")
    sin_beta = max(-1.0, min(1.0, float(np.dot(h / h_norm, s / s_norm))))
    return math.asin(sin_beta)
