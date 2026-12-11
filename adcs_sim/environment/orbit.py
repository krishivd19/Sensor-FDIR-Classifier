"""Orbital propagators: Keplerian + J2 (Cowell RK4) and SGP4 (from TLE)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sgp4.api import Satrec

from adcs_sim.config.schema import KeplerianOrbitConfig, OrbitConfig
from adcs_sim.core.frames import dcm_eci_to_ecef, ecef_to_geodetic_wgs84, rot_z, teme_to_eci
from adcs_sim.core.integrator import rk4_step
from adcs_sim.core.time import datetime_to_jd, datetime_to_jd_parts, ensure_utc

FloatArray = NDArray[np.float64]

_KM_TO_M: float = 1000.0
_SINGULAR_TOL: float = 1e-10
_TWO_PI: float = 2.0 * math.pi


@dataclass(frozen=True)
class OrbitalConstants:
    """Physical constants for Earth orbital propagation."""

    mu_earth_m3_s2: float = 3.986004418e14
    re_earth_m: float = 6378137.0
    j2: float = 1.08262668e-3
    omega_earth_rad_s: float = 7.2921150e-5
    max_cowell_dt_s: float = 5.0


@dataclass(frozen=True)
class OrbitState:
    """Instantaneous spacecraft orbital state across ECI, ECEF, and WGS-84 geodetic."""

    t_s: float
    epoch_utc: datetime
    jd_utc: float
    r_eci_m: FloatArray
    v_eci_m_s: FloatArray
    r_ecef_m: FloatArray
    lat_rad: float
    lon_rad: float
    alt_m: float


def keplerian_period_s(
    orbit_cfg: OrbitConfig,
    constants: OrbitalConstants = OrbitalConstants(),
) -> float:
    """Compute nominal two-body orbital period 2*pi*sqrt(a^3 / mu) (s)."""
    if orbit_cfg.keplerian is not None:
        a_m = constants.re_earth_m + orbit_cfg.keplerian.alt_km * _KM_TO_M
        return _TWO_PI * math.sqrt((a_m**3) / constants.mu_earth_m3_s2)

    assert orbit_cfg.tle is not None
    sat = Satrec.twoline2rv(orbit_cfg.tle[0], orbit_cfg.tle[1])
    # sat.no_kozai is mean motion in rad/min
    mean_motion_rad_s = float(sat.no_kozai) / 60.0
    return _TWO_PI / mean_motion_rad_s


def keplerian_to_rv_eci(
    kep: KeplerianOrbitConfig,
    constants: OrbitalConstants = OrbitalConstants(),
) -> tuple[FloatArray, FloatArray]:
    """Convert classical Keplerian elements to ECI (r_m, v_m_s) via Vallado Alg. 10."""
    a_m = constants.re_earth_m + kep.alt_km * _KM_TO_M
    ecc = kep.ecc
    inc = math.radians(kep.inc_deg)
    raan = math.radians(kep.raan_deg)
    argp = math.radians(kep.argp_deg)
    nu = math.radians(kep.ta_deg)

    p_m = a_m * (1.0 - ecc * ecc)

    # Handle circular / equatorial special cases cleanly
    if ecc < _SINGULAR_TOL and (inc < _SINGULAR_TOL or abs(inc - math.pi) < _SINGULAR_TOL):
        nu_eff = (raan + argp + nu) % _TWO_PI
        raan_eff = 0.0
        argp_eff = 0.0
    elif ecc < _SINGULAR_TOL:
        nu_eff = (argp + nu) % _TWO_PI
        raan_eff = raan
        argp_eff = 0.0
    elif inc < _SINGULAR_TOL or abs(inc - math.pi) < _SINGULAR_TOL:
        argp_eff = (raan + argp) % _TWO_PI
        raan_eff = 0.0
        nu_eff = nu
    else:
        raan_eff = raan
        argp_eff = argp
        nu_eff = nu

    cos_nu, sin_nu = math.cos(nu_eff), math.sin(nu_eff)
    denom = 1.0 + ecc * cos_nu
    r_pqw = np.array(
        [p_m * cos_nu / denom, p_m * sin_nu / denom, 0.0],
        dtype=np.float64,
    )
    sqrt_mu_p = math.sqrt(constants.mu_earth_m3_s2 / p_m)
    v_pqw = np.array(
        [-sqrt_mu_p * sin_nu, sqrt_mu_p * (ecc + cos_nu), 0.0],
        dtype=np.float64,
    )

    # PQW -> ECI: R_z(-raan) @ R_x(-inc) @ R_z(-argp)
    # Using passive rot_x/rot_z where rot_z(-ang) is active rotation by +ang:
    c_eci_pqw = (
        rot_z(-raan_eff)
        @ np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(inc), -math.sin(inc)],
                [0.0, math.sin(inc), math.cos(inc)],
            ],
            dtype=np.float64,
        )
        @ rot_z(-argp_eff)
    )
    return (
        np.asarray(c_eci_pqw @ r_pqw, dtype=np.float64),
        np.asarray(c_eci_pqw @ v_pqw, dtype=np.float64),
    )


def j2_acceleration_eci(
    r_eci_m: ArrayLike,
    constants: OrbitalConstants = OrbitalConstants(),
) -> FloatArray:
    """Compute two-body + J2 gravitational acceleration in ECI (m/s^2)."""
    r = np.asarray(r_eci_m, dtype=np.float64)
    r_mag = float(np.linalg.norm(r))
    if r_mag <= _SINGULAR_TOL:
        raise ValueError("Position norm must be positive.")

    mu = constants.mu_earth_m3_s2
    a_two_body = -(mu / (r_mag**3)) * r

    z_r_sq = (float(r[2]) / r_mag) ** 2
    factor = 1.5 * constants.j2 * mu * (constants.re_earth_m**2) / (r_mag**5)
    a_j2 = factor * np.array(
        [
            r[0] * (5.0 * z_r_sq - 1.0),
            r[1] * (5.0 * z_r_sq - 1.0),
            r[2] * (5.0 * z_r_sq - 3.0),
        ],
        dtype=np.float64,
    )
    return np.asarray(a_two_body + a_j2, dtype=np.float64)


def propagate_kepler_j2_step(
    r_eci_m: ArrayLike,
    v_eci_m_s: ArrayLike,
    dt_s: float,
    constants: OrbitalConstants = OrbitalConstants(),
) -> tuple[FloatArray, FloatArray]:
    """Advance (r_eci_m, v_eci_m_s) by dt_s via sub-stepped RK4 Cowell J2 integration."""
    if dt_s == 0.0:
        return (
            np.array(r_eci_m, dtype=np.float64, copy=True),
            np.array(v_eci_m_s, dtype=np.float64, copy=True),
        )
    if dt_s < 0.0:
        raise ValueError(f"dt_s must be non-negative, got {dt_s}.")

    n_sub = max(1, int(math.ceil(dt_s / constants.max_cowell_dt_s)))
    h = dt_s / n_sub
    state = np.concatenate(
        [np.asarray(r_eci_m, dtype=np.float64), np.asarray(v_eci_m_s, dtype=np.float64)]
    )

    def _rhs(_t: float, y: FloatArray) -> FloatArray:
        pos = y[:3]
        vel = y[3:]
        acc = j2_acceleration_eci(pos, constants)
        return np.concatenate([vel, acc]).astype(np.float64)

    for idx in range(n_sub):
        state = rk4_step(_rhs, idx * h, state, h)

    return np.array(state[:3], dtype=np.float64, copy=True), np.array(
        state[3:], dtype=np.float64, copy=True
    )


def build_orbit_state(
    t_s: float,
    epoch_utc: datetime,
    r_eci_m: ArrayLike,
    v_eci_m_s: ArrayLike,
) -> OrbitState:
    """Construct complete OrbitState (ECI, ECEF, WGS-84 geodetic) from ECI state & epoch."""
    utc = ensure_utc(epoch_utc)
    jd_utc = datetime_to_jd(utc)
    r_eci = np.array(r_eci_m, dtype=np.float64, copy=True)
    v_eci = np.array(v_eci_m_s, dtype=np.float64, copy=True)
    r_ecef = np.asarray(dcm_eci_to_ecef(jd_utc) @ r_eci, dtype=np.float64)
    lat_rad, lon_rad, alt_m = ecef_to_geodetic_wgs84(r_ecef)
    return OrbitState(
        t_s=float(t_s),
        epoch_utc=utc,
        jd_utc=jd_utc,
        r_eci_m=r_eci,
        v_eci_m_s=v_eci,
        r_ecef_m=r_ecef,
        lat_rad=lat_rad,
        lon_rad=lon_rad,
        alt_m=alt_m,
    )


def propagate_sgp4_at_datetime(satrec: Satrec, dt_utc: datetime) -> tuple[FloatArray, FloatArray]:
    """Evaluate SGP4 at dt_utc and explicitly transform TEME -> ECI (J2000)."""
    utc = ensure_utc(dt_utc)
    jd_day, jd_frac = datetime_to_jd_parts(utc)
    err, r_teme_km, v_teme_km_s = satrec.sgp4(jd_day, jd_frac)
    if err != 0:
        raise RuntimeError(f"SGP4 propagation failed with error code {err} at {utc.isoformat()}.")
    r_teme_m = np.asarray(r_teme_km, dtype=np.float64) * _KM_TO_M
    v_teme_m_s = np.asarray(v_teme_km_s, dtype=np.float64) * _KM_TO_M
    return teme_to_eci(r_teme_m, v_teme_m_s, jd_day + jd_frac)


def propagate_orbit_trajectory(
    orbit_cfg: OrbitConfig,
    start_epoch_utc: datetime,
    times_s: ArrayLike,
    *,
    prop_mode: str = "auto",
    constants: OrbitalConstants = OrbitalConstants(),
) -> list[OrbitState]:
    """Propagate an orbit over an ascending sequence of simulation times (s)."""
    t_arr = np.asarray(times_s, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("times_s must be a non-empty 1D array.")
    if np.any(np.diff(t_arr) < 0.0):
        raise ValueError("times_s must be non-decreasing.")

    utc0 = ensure_utc(start_epoch_utc)
    use_sgp4 = prop_mode == "sgp4" or (prop_mode == "auto" and orbit_cfg.tle is not None)

    states: list[OrbitState] = []
    if use_sgp4:
        if orbit_cfg.tle is None:
            raise ValueError("SGP4 propagator requires orbit.tle.")
        satrec = Satrec.twoline2rv(orbit_cfg.tle[0], orbit_cfg.tle[1])
        for t_val in t_arr:
            t_f = float(t_val)
            dt_now = utc0 + timedelta(seconds=t_f)
            r_eci, v_eci = propagate_sgp4_at_datetime(satrec, dt_now)
            states.append(build_orbit_state(t_f, dt_now, r_eci, v_eci))
        return states

    if orbit_cfg.keplerian is None:
        raise ValueError("Keplerian+J2 propagator requires orbit.keplerian.")
    r_curr, v_curr = keplerian_to_rv_eci(orbit_cfg.keplerian, constants)
    t_prev = 0.0
    for t_val in t_arr:
        t_f = float(t_val)
        if t_f > t_prev:
            r_curr, v_curr = propagate_kepler_j2_step(r_curr, v_curr, t_f - t_prev, constants)
            t_prev = t_f
        dt_now = utc0 + timedelta(seconds=t_f)
        states.append(build_orbit_state(t_f, dt_now, r_curr, v_curr))
    return states
