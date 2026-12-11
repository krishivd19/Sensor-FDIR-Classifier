# Verification Reference Data (`tests/data`)

## `vallado_sgp4_6251_ref.csv`
- **Source:** Official AIAA 2006-6753 (*Revisiting Spacetrack Report #3*) SGP4 verification dataset (`SGP4-VER.TLE` / `tcppver.out` bundled with `sgp4==2.27`, NORAD catalog `06251`, DELTA 1 DEB, near-Earth LEO moderate drag case, perigee 377.26 km, inclination 58.0579 deg).
- **TLE:**
  - `1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985`
  - `2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774`
- **Columns:** `t_since_min, x_teme_km, y_teme_km, z_teme_km, vx_teme_km_s, vy_teme_km_s, vz_teme_km_s`
- **Note:** External GMAT/STK executables are not installed in the build environment; therefore this directory holds the published AIAA 2006-6753 reference table for SGP4 verification alongside cross-checks against Keplerian+$J_2$ and analytical eclipse equations. (GMAT/STK CSV cross-validation is scheduled in Phase 10.)

## `basilisk_rw_feedback_ref.csv`
- **Source:** Independent `scipy.integrate.solve_ivp(method="DOP853", rtol=1e-12, atol=1e-14)` integration of the standard 3-axis reaction-wheel attitude stabilization scenario (modeled after Basilisk's `scenarioAttitudeFeedbackRW` / Schaub & Junkins Ch. 8 rigid-body + RW equations: $J = \operatorname{diag}(0.04, 0.035, 0.015)\;\text{kg}\cdot\text{m}^2$, $q_0 = [0.85, -0.30, 0.35, 0.25]$, $\boldsymbol{\omega}_0 = [0.08, -0.05, 0.06]\;\text{rad/s}$, 3 orthogonal wheels with $\tau_{\max} = 0.002\;\text{N}\cdot\text{m}$, PD feedback $\omega_n = 0.25\;\text{rad/s}, \zeta = 0.707$).
- **Note:** External Basilisk C++ and GMAT/STK GUI executables are not installed in this build environment; cross-validation compares `adcs-sim` against this independent 8th-order adaptive `DOP853` reference and AIAA 2006-6753 `tcppver.out` (`vallado_sgp4_6251_ref.csv`).
