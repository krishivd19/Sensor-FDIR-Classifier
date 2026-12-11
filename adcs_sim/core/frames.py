"""Coordinate frame transformations: ECI (J2000), TEME, ECEF, WGS-84 Geodetic, NED, LVLH.

All DCMs follow passive coordinate transformation convention:
    v_B = C_{B,A} @ v_A
matching docs/conventions.md.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.core.quaternion import dcm_to_quat
from adcs_sim.core.time import gmst_rad, julian_centuries_j2000

FloatArray = NDArray[np.float64]

_WGS84_A_M: float = 6378137.0
_WGS84_F: float = 1.0 / 298.257223563
_WGS84_E2: float = _WGS84_F * (2.0 - _WGS84_F)
_ARCSEC_TO_RAD: float = math.pi / (180.0 * 3600.0)
_DEG_TO_RAD: float = math.pi / 180.0
_GEODETIC_TOL: float = 1e-12
_GEODETIC_MAX_ITER: int = 12
_NORM_TOL: float = 1e-12


def rot_x(angle_rad: float) -> FloatArray:
    """Passive elementary rotation matrix about +X axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float64)


def rot_y(angle_rad: float) -> FloatArray:
    """Passive elementary rotation matrix about +Y axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)


def rot_z(angle_rad: float) -> FloatArray:
    """Passive elementary rotation matrix about +Z axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def dcm_eci_to_ecef(jd_utc: float) -> FloatArray:
    """Return 3x3 DCM transforming ECI vectors to ECEF via GMST."""
    return rot_z(gmst_rad(jd_utc))


def dcm_ecef_to_eci(jd_utc: float) -> FloatArray:
    """Return 3x3 DCM transforming ECEF vectors to ECI."""
    return np.array(dcm_eci_to_ecef(jd_utc).T, dtype=np.float64, copy=True)


def dcm_teme_to_eci(jd_utc: float) -> FloatArray:
    """Return 3x3 DCM transforming TEME (SGP4) vectors to ECI (J2000).

    Applies equation of the equinoxes (TEME -> TOD), simplified IAU-1980 nutation
    (TOD -> MOD), and IAU-1976 precession (MOD -> J2000).
    """
    t = julian_centuries_j2000(jd_utc)

    # IAU-1976 precession angles (arcsec -> rad)
    zeta = (2306.2181 * t + 0.30188 * t**2 + 0.017998 * t**3) * _ARCSEC_TO_RAD
    theta = (2004.3109 * t - 0.42665 * t**2 - 0.041833 * t**3) * _ARCSEC_TO_RAD
    z = (2306.2181 * t + 1.09468 * t**2 + 0.018203 * t**3) * _ARCSEC_TO_RAD
    c_j2000_mod = rot_z(zeta) @ rot_y(-theta) @ rot_z(z)

    # Mean obliquity of the ecliptic (arcsec -> rad)
    eps0 = (
        84381.448 - 46.8150 * t - 0.00059 * t**2 + 0.001813 * t**3
    ) * _ARCSEC_TO_RAD

    # Leading IAU-1980 nutation terms (longitude of ascending node & mean Sun/Moon)
    omega_node = (125.04452 - 1934.136261 * t) * _DEG_TO_RAD
    l_sun = (280.4665 + 36000.7698 * t) * _DEG_TO_RAD
    l_moon = (218.3165 + 481267.8813 * t) * _DEG_TO_RAD

    d_psi = (
        -17.20 * math.sin(omega_node)
        - 1.32 * math.sin(2.0 * l_sun)
        - 0.23 * math.sin(2.0 * l_moon)
        + 0.21 * math.sin(2.0 * omega_node)
    ) * _ARCSEC_TO_RAD
    d_eps = (
        9.20 * math.cos(omega_node)
        + 0.57 * math.cos(2.0 * l_sun)
        + 0.10 * math.cos(2.0 * l_moon)
        - 0.09 * math.cos(2.0 * omega_node)
    ) * _ARCSEC_TO_RAD
    eps_true = eps0 + d_eps

    # MOD -> TOD: rot_x(-eps_true) @ rot_z(-d_psi) @ rot_x(eps0)
    # Transpose gives TOD -> MOD:
    c_mod_tod = rot_x(-eps0) @ rot_z(d_psi) @ rot_x(eps_true)

    # TEME -> TOD: equation of equinoxes rotation about Z
    eq_equinox = d_psi * math.cos(eps_true)
    c_tod_teme = rot_z(-eq_equinox)

    return np.asarray(c_j2000_mod @ c_mod_tod @ c_tod_teme, dtype=np.float64)


def teme_to_eci(
    r_teme_m: ArrayLike, v_teme_m_s: ArrayLike, jd_utc: float
) -> tuple[FloatArray, FloatArray]:
    """Transform TEME position and velocity to ECI (J2000)."""
    r_t = np.asarray(r_teme_m, dtype=np.float64)
    v_t = np.asarray(v_teme_m_s, dtype=np.float64)
    c = dcm_teme_to_eci(jd_utc)
    return np.asarray(c @ r_t, dtype=np.float64), np.asarray(c @ v_t, dtype=np.float64)


def ecef_to_geodetic_wgs84(r_ecef_m: ArrayLike) -> tuple[float, float, float]:
    """Convert ECEF position (m) to WGS-84 (lat_rad, lon_rad, alt_m)."""
    r = np.asarray(r_ecef_m, dtype=np.float64)
    if r.shape != (3,):
        raise ValueError(f"Expected 3-vector r_ecef_m, got {r.shape}.")
    x, y, z = float(r[0]), float(r[1]), float(r[2])
    p = math.hypot(x, y)
    lon_rad = math.atan2(y, x)

    if p < _NORM_TOL:
        lat_rad = math.copysign(0.5 * math.pi, z)
        b = _WGS84_A_M * (1.0 - _WGS84_F)
        alt_m = abs(z) - b
        return lat_rad, lon_rad, alt_m

    lat = math.atan2(z, p * (1.0 - _WGS84_E2))
    n = _WGS84_A_M
    for _ in range(_GEODETIC_MAX_ITER):
        sin_lat = math.sin(lat)
        n = _WGS84_A_M / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
        lat_next = math.atan2(z + _WGS84_E2 * n * sin_lat, p)
        if abs(lat_next - lat) < _GEODETIC_TOL:
            lat = lat_next
            break
        lat = lat_next

    cos_lat = math.cos(lat)
    sin_lat = math.sin(lat)
    n = _WGS84_A_M / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    if abs(cos_lat) > 1e-6:
        alt_m = (p / cos_lat) - n
    else:
        alt_m = (abs(z) / abs(sin_lat)) - n * (1.0 - _WGS84_E2)
    return lat, lon_rad, alt_m


def geodetic_to_ecef_wgs84(lat_rad: float, lon_rad: float, alt_m: float) -> FloatArray:
    """Convert WGS-84 (lat_rad, lon_rad, alt_m) to ECEF position (m)."""
    sin_lat = math.sin(lat_rad)
    cos_lat = math.cos(lat_rad)
    n = _WGS84_A_M / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    x = (n + alt_m) * cos_lat * math.cos(lon_rad)
    y = (n + alt_m) * cos_lat * math.sin(lon_rad)
    z = (n * (1.0 - _WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def dcm_ned_to_ecef(lat_rad: float, lon_rad: float) -> FloatArray:
    """Return 3x3 DCM transforming North-East-Down (NED) vector to ECEF."""
    s_lat, c_lat = math.sin(lat_rad), math.cos(lat_rad)
    s_lon, c_lon = math.sin(lon_rad), math.cos(lon_rad)
    north = np.array([-s_lat * c_lon, -s_lat * s_lon, c_lat], dtype=np.float64)
    east = np.array([-s_lon, c_lon, 0.0], dtype=np.float64)
    down = np.array([-c_lat * c_lon, -c_lat * s_lon, -s_lat], dtype=np.float64)
    return np.column_stack((north, east, down)).astype(np.float64)


def lvlh_dcm_from_rv(r_eci_m: ArrayLike, v_eci_m_s: ArrayLike) -> FloatArray:
    """Return C_{LVLH, ECI} per docs/conventions.md: z=nadir, y=-orbit_normal, x=y x z."""
    r = np.asarray(r_eci_m, dtype=np.float64)
    v = np.asarray(v_eci_m_s, dtype=np.float64)
    r_norm = float(np.linalg.norm(r))
    if r_norm <= _NORM_TOL:
        raise ValueError("Position vector must be non-zero to define LVLH.")
    h = np.cross(r, v)
    h_norm = float(np.linalg.norm(h))
    if h_norm <= _NORM_TOL:
        raise ValueError("Orbital angular momentum r x v must be non-zero to define LVLH.")

    z_lvlh = -r / r_norm
    y_lvlh = -h / h_norm
    x_lvlh = np.cross(y_lvlh, z_lvlh)
    x_lvlh = x_lvlh / float(np.linalg.norm(x_lvlh))
    return np.vstack((x_lvlh, y_lvlh, z_lvlh)).astype(np.float64)


def lvlh_quat_from_rv(r_eci_m: ArrayLike, v_eci_m_s: ArrayLike) -> FloatArray:
    """Return unit quaternion q_{LVLH, ECI} (ECI -> LVLH)."""
    return dcm_to_quat(lvlh_dcm_from_rv(r_eci_m, v_eci_m_s))


def lvlh_angular_velocity_lvlh(r_eci_m: ArrayLike, v_eci_m_s: ArrayLike) -> FloatArray:
    """Return angular velocity of LVLH wrt ECI expressed in LVLH frame (rad/s)."""
    r = np.asarray(r_eci_m, dtype=np.float64)
    v = np.asarray(v_eci_m_s, dtype=np.float64)
    r_sq = float(np.dot(r, r))
    if r_sq <= _NORM_TOL:
        raise ValueError("Position vector must be non-zero.")
    h_mag = float(np.linalg.norm(np.cross(r, v)))
    return np.array([0.0, -h_mag / r_sq, 0.0], dtype=np.float64)
