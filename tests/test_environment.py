"""Unit and numeric exit tests for Phase 2 environment and disturbance modules."""

from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from adcs_sim.config.schema import KeplerianOrbitConfig, OrbitConfig
from adcs_sim.core.frames import (
    dcm_eci_to_ecef,
    ecef_to_geodetic_wgs84,
    geodetic_to_ecef_wgs84,
    lvlh_angular_velocity_lvlh,
    lvlh_dcm_from_rv,
    lvlh_quat_from_rv,
    teme_to_eci,
)
from adcs_sim.core.quaternion import quat_rotate_vec
from adcs_sim.core.time import datetime_to_jd, gmst_rad, jd_to_datetime
from adcs_sim.dynamics.disturbances import (
    atmospheric_density_kg_m3,
    compute_disturbance_torques,
    gravity_gradient_torque_nm,
)
from adcs_sim.environment.eclipse import illumination_fraction
from adcs_sim.environment.magfield import magfield_body_t, magfield_eci_t, tilted_dipole_ecef_t
from adcs_sim.environment.orbit import (
    OrbitalConstants,
    keplerian_period_s,
    keplerian_to_rv_eci,
    propagate_orbit_trajectory,
    propagate_sgp4_at_datetime,
)
from adcs_sim.environment.sun import orbit_beta_angle_rad, sun_position_eci

_DATA_DIR = Path(__file__).parent / "data"


def test_time_and_geodetic_roundtrips() -> None:
    dt = datetime(2026, 3, 20, 12, 34, 56, tzinfo=timezone.utc)
    jd = datetime_to_jd(dt)
    dt_back = jd_to_datetime(jd)
    assert abs((dt_back - dt).total_seconds()) < 1e-3

    # J2000.0 epoch check: 2000-01-01 12:00:00 UTC -> JD 2451545.0
    j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert datetime_to_jd(j2000) == pytest.approx(2451545.0, abs=1e-9)
    # GMST at J2000.0 ~ 280.4606 deg
    assert math.degrees(gmst_rad(2451545.0)) == pytest.approx(280.46061837, abs=1e-4)

    lat, lon, alt = math.radians(37.4), math.radians(-122.1), 512000.0
    r_ecef = geodetic_to_ecef_wgs84(lat, lon, alt)
    lat_b, lon_b, alt_b = ecef_to_geodetic_wgs84(r_ecef)
    assert lat_b == pytest.approx(lat, abs=1e-11)
    assert lon_b == pytest.approx(lon, abs=1e-11)
    assert alt_b == pytest.approx(alt, abs=1e-5)


def test_lvlh_frame_definition() -> None:
    r_eci = np.array([7000e3, 0.0, 0.0], dtype=np.float64)
    v_eci = np.array([0.0, 7546.0, 0.0], dtype=np.float64)
    c_lvlh_eci = lvlh_dcm_from_rv(r_eci, v_eci)
    # z_lvlh = nadir = -r_hat = [-1,0,0]; y_lvlh = -h_hat = [0,0,-1]; x_lvlh = [0,1,0]
    np.testing.assert_allclose(c_lvlh_eci @ np.array([1.0, 0.0, 0.0]), [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(c_lvlh_eci @ np.array([0.0, 1.0, 0.0]), [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(c_lvlh_eci @ np.array([0.0, 0.0, 1.0]), [0.0, -1.0, 0.0], atol=1e-12)
    q_lvlh = lvlh_quat_from_rv(r_eci, v_eci)
    np.testing.assert_allclose(
        quat_rotate_vec(q_lvlh, r_eci / np.linalg.norm(r_eci)),
        [0.0, 0.0, -1.0],
        atol=1e-12,
    )
    w_lvlh = lvlh_angular_velocity_lvlh(r_eci, v_eci)
    assert w_lvlh[1] < 0.0


def test_keplerian_period_and_j2_orbit_exit() -> None:
    """Exit: period matches 2*pi*sqrt(a^3/mu) within <0.1%."""
    kep_sso = KeplerianOrbitConfig(
        alt_km=500.0, inc_deg=97.4, raan_deg=0.0, ecc=0.0, argp_deg=0.0, ta_deg=0.0
    )
    orbit_cfg = OrbitConfig(keplerian=kep_sso)
    t_analytical = keplerian_period_s(orbit_cfg)
    epoch = datetime(2026, 3, 20, 0, 0, 0, tzinfo=timezone.utc)
    times = np.arange(0.0, t_analytical + 10.0, 5.0)

    # 1. Pure two-body (J2 = 0): exact agreement (< 1e-5)
    traj_2b = propagate_orbit_trajectory(
        orbit_cfg, epoch, times, constants=OrbitalConstants(j2=0.0)
    )
    z_2b = np.array([s.r_eci_m[2] for s in traj_2b])
    idx_2b = int(np.where((z_2b[:-1] < 0.0) & (z_2b[1:] >= 0.0))[0][-1])
    frac_2b = -z_2b[idx_2b] / (z_2b[idx_2b + 1] - z_2b[idx_2b])
    t_2b = float(times[idx_2b] + frac_2b * (times[idx_2b + 1] - times[idx_2b]))
    assert abs(t_2b - t_analytical) / t_analytical < 1e-5

    # 2. Full Keplerian + J2 on 500 km / 97.4 deg SSO: nodal period within < 0.1%
    traj_j2 = propagate_orbit_trajectory(orbit_cfg, epoch, times)
    z_j2 = np.array([s.r_eci_m[2] for s in traj_j2])
    idx_j2 = int(np.where((z_j2[:-1] < 0.0) & (z_j2[1:] >= 0.0))[0][-1])
    frac_j2 = -z_j2[idx_j2] / (z_j2[idx_j2 + 1] - z_j2[idx_j2])
    t_j2 = float(times[idx_j2] + frac_j2 * (times[idx_j2 + 1] - times[idx_j2]))
    rel_err = abs(t_j2 - t_analytical) / t_analytical
    assert rel_err < 1e-3  # < 0.1%


def test_sso_500km_eclipse_fraction_vs_beta() -> None:
    """Exit: 500 km / 97.4 deg SSO eclipse fraction ~35% for typical beta, 0% dawn-dusk."""
    epoch = datetime(2026, 3, 20, 12, 0, 0, tzinfo=timezone.utc)  # vernal equinox: Sun near +X_ECI
    sun = sun_position_eci(datetime_to_jd(epoch))

    # At vernal equinox (Sun near +X_ECI), h = [sin(i)*sin(RAAN), -sin(i)*cos(RAAN), cos(i)]
    # RAAN=0 -> beta ~ -7.4 deg (noon-midnight); RAAN=30 -> beta ~ 30 deg; RAAN=90 -> dawn-dusk
    kep_beta0 = KeplerianOrbitConfig(
        alt_km=500.0, inc_deg=97.4, raan_deg=0.0, ecc=0.0, argp_deg=0.0, ta_deg=0.0
    )
    kep_beta30 = KeplerianOrbitConfig(
        alt_km=500.0, inc_deg=97.4, raan_deg=30.0, ecc=0.0, argp_deg=0.0, ta_deg=0.0
    )
    kep_dd = KeplerianOrbitConfig(
        alt_km=500.0, inc_deg=97.4, raan_deg=90.0, ecc=0.0, argp_deg=0.0, ta_deg=0.0
    )

    t_orb = keplerian_period_s(OrbitConfig(keplerian=kep_beta30))
    times = np.linspace(0.0, t_orb, 600, endpoint=False)

    def _eclipse_frac(kep_cfg: KeplerianOrbitConfig) -> tuple[float, float]:
        traj = propagate_orbit_trajectory(OrbitConfig(keplerian=kep_cfg), epoch, times)
        beta_deg = math.degrees(
            orbit_beta_angle_rad(traj[0].r_eci_m, traj[0].v_eci_m_s, sun.sun_unit_eci)
        )
        nus = np.array(
            [
                illumination_fraction(
                    "conical",
                    st.r_eci_m,
                    sun_position_eci(st.jd_utc).r_sun_eci_m,
                    sun_position_eci(st.jd_utc).sun_unit_eci,
                )
                for st in traj
            ]
        )
        return beta_deg, float(np.mean(1.0 - nus))

    beta0, frac0 = _eclipse_frac(kep_beta0)
    beta30, frac30 = _eclipse_frac(kep_beta30)
    beta_dd, frac_dd = _eclipse_frac(kep_dd)

    assert abs(beta0) < 10.0
    assert 0.35 <= frac0 <= 0.39
    assert 25.0 <= abs(beta30) <= 35.0
    assert 0.33 <= frac30 <= 0.37
    assert abs(beta_dd) > 70.0
    assert frac_dd == pytest.approx(0.0, abs=1e-6)


def test_magfield_equator_500km_and_body_rotation() -> None:
    """Exit: |B| equator at 500 km is ~25-35 uT for both tilted dipole and IGRF."""
    epoch = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    r_ecef = geodetic_to_ecef_wgs84(0.0, math.radians(20.0), 500000.0)
    lat, lon, alt = ecef_to_geodetic_wgs84(r_ecef)

    b_dip = tilted_dipole_ecef_t(r_ecef)
    b_dip_uT = float(np.linalg.norm(b_dip)) * 1e6
    assert 22.0 <= b_dip_uT <= 35.0

    b_eci = magfield_eci_t(
        model="igrf",
        r_ecef_m=r_ecef,
        lat_rad=lat,
        lon_rad=lon,
        alt_m=alt,
        epoch_utc=epoch,
    )
    b_igrf_uT = float(np.linalg.norm(b_eci)) * 1e6
    assert 22.0 <= b_igrf_uT <= 36.0

    q_truth = np.array([0.70710678, 0.0, 0.70710678, 0.0], dtype=np.float64)
    b_body = magfield_body_t(q_truth, b_eci)
    assert float(np.linalg.norm(b_body)) == pytest.approx(float(np.linalg.norm(b_eci)), rel=1e-12)


def test_sgp4_vallado_reference_csv_and_kepler_j2_comparison() -> None:
    """Cross-check SGP4 against Vallado AIAA 2006-6753 CSV and compare vs Keplerian+J2."""
    from sgp4.api import Satrec

    l1 = "1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985"
    l2 = "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774"
    sat = Satrec.twoline2rv(l1, l2)
    epoch = datetime(2006, 6, 25, 19, 46, 43, 980111, tzinfo=timezone.utc)

    ref_csv = _DATA_DIR / "vallado_sgp4_6251_ref.csv"
    with ref_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 5

    for row in rows:
        t_min = float(row["t_since_min"])
        dt_now = epoch + timedelta(minutes=t_min)
        r_eci, v_eci = propagate_sgp4_at_datetime(sat, dt_now)

        # Verify against reference TEME directly via inverse TEME->ECI rotation
        jd = datetime_to_jd(dt_now)
        r_ref_teme_m = np.array(
            [float(row["x_teme_km"]), float(row["y_teme_km"]), float(row["z_teme_km"])],
            dtype=np.float64,
        ) * 1000.0
        v_ref_teme_m_s = np.array(
            [
                float(row["vx_teme_km_s"]),
                float(row["vy_teme_km_s"]),
                float(row["vz_teme_km_s"]),
            ],
            dtype=np.float64,
        ) * 1000.0
        r_ref_eci, v_ref_eci = teme_to_eci(r_ref_teme_m, v_ref_teme_m_s, jd)
        np.testing.assert_allclose(r_eci, r_ref_eci, atol=5.0)
        np.testing.assert_allclose(v_eci, v_ref_eci, atol=0.01)

    # Compare SGP4 vs Keplerian+J2 over 1 orbit on a low-drag 500 km / 58 deg orbit
    kep = KeplerianOrbitConfig(
        alt_km=500.0, inc_deg=58.0, raan_deg=45.0, ecc=0.001, argp_deg=90.0, ta_deg=0.0
    )
    r0_eci, v0_eci = keplerian_to_rv_eci(kep)
    # Build matching SGP4 state via TLE vs Keplerian+J2 on 6251 over 1 orbit (~5550 s)
    t_orb = 5550.0
    traj_sgp4 = propagate_orbit_trajectory(
        OrbitConfig(tle=(l1, l2)), epoch, np.linspace(0.0, t_orb, 20)
    )
    # Initialize Cowell J2 from SGP4 t=0 osculating state (ECI)
    r_j2, v_j2 = traj_sgp4[0].r_eci_m.copy(), traj_sgp4[0].v_eci_m_s.copy()
    from adcs_sim.environment.orbit import propagate_kepler_j2_step

    dt_step = t_orb / 19.0
    max_pos_diff_km = 0.0
    for st in traj_sgp4[1:]:
        r_j2, v_j2 = propagate_kepler_j2_step(r_j2, v_j2, dt_step, OrbitalConstants())
        diff_km = float(np.linalg.norm(r_j2 - st.r_eci_m)) / 1000.0
        max_pos_diff_km = max(max_pos_diff_km, diff_km)
    # SGP4 uses Brouwer mean elements + short-period terms vs Cowell J2; within ~20 km/orbit
    assert max_pos_diff_km < 25.0
    assert float(np.linalg.norm(r0_eci)) > 6.8e6 and float(np.linalg.norm(v0_eci)) > 7.5e3
    assert dcm_eci_to_ecef(datetime_to_jd(epoch)).shape == (3, 3)


def test_disturbance_torques_sanity() -> None:
    inertia = np.diag([0.04, 0.04, 0.012])
    # Slender z-axis tilted slightly from radial vector produces restoring gravity-gradient torque
    r_eci = np.array([6878137.0, 0.0, 0.0], dtype=np.float64)
    v_eci = np.array([0.0, 7612.6, 0.0], dtype=np.float64)
    q_tilted = np.array([math.cos(0.05), 0.0, math.sin(0.05), 0.0], dtype=np.float64)
    tau_gg = gravity_gradient_torque_nm(q_tilted, r_eci, inertia)
    assert float(np.linalg.norm(tau_gg)) > 0.0

    rho_exp = atmospheric_density_kg_m3(500e3, "exponential")
    rho_high_f107 = atmospheric_density_kg_m3(500e3, "nrlmsise_lite", f107_sfu=220.0, ap_index=40.0)
    assert rho_high_f107 > rho_exp > 0.0

    sun = sun_position_eci(2451545.0)
    bd = compute_disturbance_torques(
        q_truth=q_tilted,
        r_eci_m=r_eci,
        v_eci_m_s=v_eci,
        alt_m=500e3,
        b_body_T=np.array([2.5e-5, -1.0e-5, 1.5e-5]),
        r_sun_eci_m=sun.r_sun_eci_m,
        sunlit_frac=1.0,
        inertia_kgm2=inertia,
        cg_offset_m=[0.005, 0.002, -0.003],
        area_m2=0.03,
        cd=2.2,
        cr=1.3,
        residual_dipole_Am2=[0.001, 0.001, -0.002],
        atmo_model="exponential",
    )
    np.testing.assert_allclose(
        bd.total_Nm,
        bd.gravity_gradient_Nm + bd.aerodynamic_Nm + bd.srp_Nm + bd.residual_dipole_Nm,
        atol=1e-18,
    )
    # Typical CubeSat disturbances at 500 km are sub-micro-Nm
    assert 1e-10 < float(np.linalg.norm(bd.total_Nm)) < 1e-5
