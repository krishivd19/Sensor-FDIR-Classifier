"""Eclipse / solar illumination models: cylindrical and conical umbra/penumbra."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

_NORM_TOL: float = 1e-12


@dataclass(frozen=True)
class EclipseConstants:
    """Earth and solar radii for eclipse shadow geometry."""

    re_earth_m: float = 6378137.0
    r_sun_m: float = 696340000.0


def eclipse_cylindrical(
    r_eci_m: ArrayLike,
    sun_unit_eci: ArrayLike,
    re_earth_m: float = EclipseConstants.re_earth_m,
) -> float:
    """Cylindrical Earth shadow model: returns 0.0 (shadow) or 1.0 (sunlit)."""
    r = np.asarray(r_eci_m, dtype=np.float64)
    s = np.asarray(sun_unit_eci, dtype=np.float64)
    s_unit = s / float(np.linalg.norm(s))
    proj = float(np.dot(r, s_unit))
    if proj >= 0.0:
        return 1.0
    perp_sq = float(np.dot(r, r)) - proj * proj
    if perp_sq < re_earth_m * re_earth_m:
        return 0.0
    return 1.0


def eclipse_conical(
    r_eci_m: ArrayLike,
    r_sun_eci_m: ArrayLike,
    constants: EclipseConstants = EclipseConstants(),
) -> float:
    """Conical umbra/penumbra illumination fraction nu in [0.0, 1.0]."""
    r = np.asarray(r_eci_m, dtype=np.float64)
    r_sun = np.asarray(r_sun_eci_m, dtype=np.float64)
    r_norm = float(np.linalg.norm(r))
    if r_norm <= _NORM_TOL:
        raise ValueError("Spacecraft position norm must be positive.")

    s_sc = r_sun - r
    d_s = float(np.linalg.norm(s_sc))
    if d_s <= _NORM_TOL:
        raise ValueError("Spacecraft-to-Sun distance must be positive.")

    # Quick dayside check: if r . s_sc > 0 (Wait: Earth center is -r relative to sc)
    a = math.asin(min(1.0, constants.r_sun_m / d_s))
    b = math.asin(min(1.0, constants.re_earth_m / r_norm))
    cos_c = max(-1.0, min(1.0, float(np.dot(-r / r_norm, s_sc / d_s))))
    c = math.acos(cos_c)

    if a + b <= c:
        return 1.0
    if c <= abs(b - a):
        if b >= a:
            return 0.0
        return max(0.0, 1.0 - (b * b) / (a * a))

    # Partial overlap (penumbra)
    x = (c * c + a * a - b * b) / (2.0 * c)
    y = math.sqrt(max(0.0, a * a - x * x))
    cos_a = max(-1.0, min(1.0, x / a))
    cos_b = max(-1.0, min(1.0, (c - x) / b))
    area_occ = a * a * math.acos(cos_a) + b * b * math.acos(cos_b) - c * y
    nu = 1.0 - area_occ / (math.pi * a * a)
    return max(0.0, min(1.0, nu))


def illumination_fraction(
    model: Literal["none", "cylindrical", "conical"],
    r_eci_m: ArrayLike,
    r_sun_eci_m: ArrayLike,
    sun_unit_eci: ArrayLike,
    constants: EclipseConstants = EclipseConstants(),
) -> float:
    """Dispatch illumination fraction nu in [0, 1] by eclipse model name."""
    if model == "none":
        return 1.0
    if model == "cylindrical":
        return eclipse_cylindrical(r_eci_m, sun_unit_eci, constants.re_earth_m)
    if model == "conical":
        return eclipse_conical(r_eci_m, r_sun_eci_m, constants)
    raise ValueError(f"Unsupported eclipse model '{model}'.")
