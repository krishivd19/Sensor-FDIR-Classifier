"""External environmental disturbance torques in the spacecraft Body frame.

Models:
- Gravity gradient: 3 * mu / r^3 * (r_hat_B x J r_hat_B)
- Aerodynamic drag: flat-plate model with Vallado exponential or NRLMSISE-lite density
- Solar radiation pressure (SRP): scaled by conical/cylindrical eclipse fraction nu
- Residual magnetic dipole: m_res x B_B
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs_sim.core.quaternion import quat_rotate_vec

FloatArray = NDArray[np.float64]

_NORM_TOL: float = 1e-12
_M_TO_KM: float = 1.0e-3

# Vallado (4th ed., Table 8-4) piecewise exponential atmosphere:
# (h0_km, rho0_kg_m3, scale_height_km)
_VALLADO_ATMO_TABLE: tuple[tuple[float, float, float], ...] = (
    (0.0, 1.225, 7.249),
    (100.0, 5.297e-7, 5.877),
    (110.0, 9.661e-8, 7.263),
    (120.0, 2.438e-8, 9.473),
    (130.0, 8.484e-9, 12.636),
    (140.0, 3.845e-9, 16.149),
    (150.0, 2.070e-9, 22.523),
    (180.0, 5.464e-10, 29.740),
    (200.0, 2.789e-10, 37.105),
    (250.0, 7.248e-11, 45.546),
    (300.0, 2.418e-11, 53.628),
    (350.0, 9.518e-12, 53.298),
    (400.0, 3.725e-12, 58.515),
    (450.0, 1.585e-12, 60.828),
    (500.0, 6.967e-13, 63.822),
    (550.0, 3.162e-13, 66.854),
    (600.0, 1.454e-13, 71.835),
    (650.0, 7.129e-14, 78.644),
    (700.0, 3.614e-14, 88.667),
    (750.0, 1.963e-14, 102.77),
    (800.0, 1.170e-14, 124.64),
    (850.0, 7.450e-15, 150.25),
    (900.0, 5.245e-15, 181.05),
    (1000.0, 3.019e-15, 268.00),
)


@dataclass(frozen=True)
class DisturbanceConstants:
    """Physical constants for environmental disturbance calculations."""

    mu_earth_m3_s2: float = 3.986004418e14
    omega_earth_rad_s: float = 7.2921150e-5
    p_srp_1au_N_m2: float = 4.56e-6
    au_m: float = 149597870700.0
    ref_f107_sfu: float = 150.0
    ref_ap_index: float = 15.0
    thermosphere_base_alt_km: float = 120.0
    thermosphere_scale_km: float = 200.0


@dataclass(frozen=True)
class DisturbanceBreakdown:
    """Individual and total external disturbance torques in Body frame (N*m)."""

    gravity_gradient_Nm: FloatArray
    aerodynamic_Nm: FloatArray
    srp_Nm: FloatArray
    residual_dipole_Nm: FloatArray
    total_Nm: FloatArray


def atmospheric_density_kg_m3(
    alt_m: float,
    model: Literal["none", "exponential", "nrlmsise_lite"],
    *,
    f107_sfu: float = 150.0,
    ap_index: float = 15.0,
    constants: DisturbanceConstants = DisturbanceConstants(),
) -> float:
    """Compute atmospheric mass density (kg/m^3) at geodetic altitude (m)."""
    if model == "none":
        return 0.0

    alt_km = max(0.0, alt_m * _M_TO_KM)
    h0, rho0, h_scale = _VALLADO_ATMO_TABLE[0]
    for band_h0, band_rho0, band_h in _VALLADO_ATMO_TABLE:
        if alt_km >= band_h0:
            h0, rho0, h_scale = band_h0, band_rho0, band_h
        else:
            break

    rho_exp = rho0 * math.exp(-(alt_km - h0) / h_scale)
    if model == "exponential":
        return rho_exp

    if model == "nrlmsise_lite":
        if alt_km <= constants.thermosphere_base_alt_km:
            return rho_exp
        t_inf = 900.0 + 2.5 * (f107_sfu - 70.0) + 1.5 * ap_index
        t_ref = 900.0 + 2.5 * (constants.ref_f107_sfu - 70.0) + 1.5 * constants.ref_ap_index
        alt_factor = (alt_km - constants.thermosphere_base_alt_km) / constants.thermosphere_scale_km
        activity_scale = math.exp(alt_factor * (1.0 - t_ref / max(300.0, t_inf)))
        return rho_exp * activity_scale

    raise ValueError(f"Unsupported atmosphere model '{model}'.")


def _cross3(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.array(
        [
            float(a[1]) * float(b[2]) - float(a[2]) * float(b[1]),
            float(a[2]) * float(b[0]) - float(a[0]) * float(b[2]),
            float(a[0]) * float(b[1]) - float(a[1]) * float(b[0]),
        ],
        dtype=np.float64,
    )


def gravity_gradient_torque_nm(
    q_truth: ArrayLike,
    r_eci_m: ArrayLike,
    inertia_kgm2: ArrayLike,
    mu_earth_m3_s2: float = DisturbanceConstants.mu_earth_m3_s2,
) -> FloatArray:
    """Compute gravity-gradient torque 3*mu/r^3 * (r_hat_B x J r_hat_B) in Body frame."""
    r = np.asarray(r_eci_m, dtype=np.float64)
    r_mag = math.sqrt(float(r[0]) ** 2 + float(r[1]) ** 2 + float(r[2]) ** 2)
    if r_mag <= _NORM_TOL:
        raise ValueError("r_eci_m must have positive norm.")
    r_hat_b = quat_rotate_vec(q_truth, r / r_mag)
    j = np.asarray(inertia_kgm2, dtype=np.float64)
    return np.asarray(
        (3.0 * mu_earth_m3_s2 / (r_mag**3)) * _cross3(r_hat_b, j @ r_hat_b),
        dtype=np.float64,
    )


def aerodynamic_torque_nm(
    q_truth: ArrayLike,
    r_eci_m: ArrayLike,
    v_eci_m_s: ArrayLike,
    rho_kg_m3: float,
    cd: float,
    area_m2: float,
    cg_offset_m: ArrayLike,
    omega_earth_rad_s: float = DisturbanceConstants.omega_earth_rad_s,
) -> FloatArray:
    """Compute flat-plate aerodynamic drag torque in Body frame."""
    if rho_kg_m3 <= 0.0:
        return np.zeros(3, dtype=np.float64)
    r = np.asarray(r_eci_m, dtype=np.float64)
    v = np.asarray(v_eci_m_s, dtype=np.float64)
    v_rel_eci = np.array(
        [
            float(v[0]) + omega_earth_rad_s * float(r[1]),
            float(v[1]) - omega_earth_rad_s * float(r[0]),
            float(v[2]),
        ],
        dtype=np.float64,
    )
    v_rel_b = quat_rotate_vec(q_truth, v_rel_eci)
    speed = math.sqrt(float(v_rel_b[0]) ** 2 + float(v_rel_b[1]) ** 2 + float(v_rel_b[2]) ** 2)
    f_aero_b = -0.5 * rho_kg_m3 * speed * v_rel_b * cd * area_m2
    lever_cp_from_cg = -np.asarray(cg_offset_m, dtype=np.float64)
    return _cross3(lever_cp_from_cg, f_aero_b)


def srp_torque_nm(
    q_truth: ArrayLike,
    r_sun_eci_m: ArrayLike,
    sunlit_frac: float,
    cr: float,
    area_m2: float,
    cg_offset_m: ArrayLike,
    constants: DisturbanceConstants = DisturbanceConstants(),
) -> FloatArray:
    """Compute solar radiation pressure torque in Body frame scaled by illumination nu."""
    if sunlit_frac <= 0.0:
        return np.zeros(3, dtype=np.float64)
    r_sun = np.asarray(r_sun_eci_m, dtype=np.float64)
    d_sun = math.sqrt(float(r_sun[0]) ** 2 + float(r_sun[1]) ** 2 + float(r_sun[2]) ** 2)
    if d_sun <= _NORM_TOL:
        raise ValueError("r_sun_eci_m must have positive norm.")
    s_hat_b = quat_rotate_vec(q_truth, r_sun / d_sun)
    p_scaled = constants.p_srp_1au_N_m2 * ((constants.au_m / d_sun) ** 2)
    f_srp_b = -sunlit_frac * p_scaled * cr * area_m2 * s_hat_b
    lever_cp_from_cg = -np.asarray(cg_offset_m, dtype=np.float64)
    return _cross3(lever_cp_from_cg, f_srp_b)


def residual_dipole_torque_nm(
    residual_dipole_Am2: ArrayLike,
    b_body_T: ArrayLike,
) -> FloatArray:
    """Compute parasitic magnetic dipole torque m_res x B_B in Body frame."""
    m_res = np.asarray(residual_dipole_Am2, dtype=np.float64)
    b_b = np.asarray(b_body_T, dtype=np.float64)
    return _cross3(m_res, b_b)


def compute_disturbance_torques(
    *,
    q_truth: ArrayLike,
    r_eci_m: ArrayLike,
    v_eci_m_s: ArrayLike,
    alt_m: float,
    b_body_T: ArrayLike,
    r_sun_eci_m: ArrayLike,
    sunlit_frac: float,
    inertia_kgm2: ArrayLike,
    cg_offset_m: ArrayLike,
    area_m2: float,
    cd: float,
    cr: float,
    residual_dipole_Am2: ArrayLike,
    atmo_model: Literal["none", "exponential", "nrlmsise_lite"] = "exponential",
    f107_sfu: float = 150.0,
    ap_index: float = 15.0,
    enable_gravity_gradient: bool = True,
    enable_aero: bool = True,
    enable_srp: bool = True,
    enable_residual_dipole: bool = True,
    constants: DisturbanceConstants = DisturbanceConstants(),
) -> DisturbanceBreakdown:
    """Compute all enabled environmental disturbance torques in Body frame."""
    zeros = np.zeros(3, dtype=np.float64)

    tau_gg = (
        gravity_gradient_torque_nm(q_truth, r_eci_m, inertia_kgm2, constants.mu_earth_m3_s2)
        if enable_gravity_gradient
        else zeros
    )
    if enable_aero:
        rho = atmospheric_density_kg_m3(
            alt_m, atmo_model, f107_sfu=f107_sfu, ap_index=ap_index, constants=constants
        )
        tau_aero = aerodynamic_torque_nm(
            q_truth,
            r_eci_m,
            v_eci_m_s,
            rho,
            cd,
            area_m2,
            cg_offset_m,
            constants.omega_earth_rad_s,
        )
    else:
        tau_aero = zeros

    tau_srp = (
        srp_torque_nm(q_truth, r_sun_eci_m, sunlit_frac, cr, area_m2, cg_offset_m, constants)
        if enable_srp
        else zeros
    )
    tau_mag = (
        residual_dipole_torque_nm(residual_dipole_Am2, b_body_T)
        if enable_residual_dipole
        else zeros
    )

    total = np.asarray(tau_gg + tau_aero + tau_srp + tau_mag, dtype=np.float64)
    return DisturbanceBreakdown(
        gravity_gradient_Nm=tau_gg,
        aerodynamic_Nm=tau_aero,
        srp_Nm=tau_srp,
        residual_dipole_Nm=tau_mag,
        total_Nm=total,
    )
