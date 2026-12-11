# ADCS Simulator — Coordinate Frames, Quaternions, Units & Architecture Conventions

> **Status:** Canonical specification (Day 1). Every module in `adcs_sim` must adhere strictly to these conventions without deviation.

---

## 1. Units

All internal computations, state vectors, and interfaces use **SI units** strictly:

| Quantity | Internal Unit | Config / Display Boundary |
|---|---|---|
| Length / Position | $\text{m}$ | `alt_km` ($\text{km} \to \text{m}$) |
| Velocity | $\text{m/s}$ | $\text{m/s}$ |
| Mass | $\text{kg}$ | `_kg` |
| Moment of inertia | $\text{kg}\cdot\text{m}^2$ | `_kgm2` |
| Time / Duration | $\text{s}$ | `_s`, `_ms` ($\text{ms} \to \text{s}$) |
| Angle | $\text{rad}$ | `_deg` ($\text{deg} \to \text{rad}$) |
| Angular rate | $\text{rad/s}$ | `_deg_s`, `_deg_h` |
| Force | $\text{N}$ | $\text{N}$ |
| Torque | $\text{N}\cdot\text{m}$ | `_Nm` |
| Angular momentum | $\text{N}\cdot\text{m}\cdot\text{s}$ | `_Nms` |
| Magnetic flux density $\mathbf{B}$ | $\text{T}$ | `_uT` ($1\,\mu\text{T} = 10^{-6}\text{ T}$) |
| Magnetic dipole moment $\mathbf{m}$ | $\text{A}\cdot\text{m}^2$ | `_Am2` |
| Gyro ARW | $\text{rad}/\sqrt{\text{s}}$ | `_deg_rt_h` |
| Gyro RRW | $\text{rad}/\text{s}^{3/2}$ | `_deg_h_rt_h` |

Config field names carry explicit unit suffixes (e.g., `mass_kg`, `dt_s`, `omega_deg_s`). Conversions happen exclusively at the config boundary or plotting/reporting layer.

---

## 2. Quaternion Convention

- **Algebra:** Hamilton convention ($i^2 = j^2 = k^2 = ijk = -1$).
- **Storage order:** Scalar-first 4-vector:
  $$q = \begin{bmatrix} q_w \\ q_x \\ q_y \\ q_z \end{bmatrix} = \begin{bmatrix} w \\ \mathbf{v} \end{bmatrix} \in \mathbb{R}^4, \qquad \|q\|_2 = 1$$
- **Identity quaternion:** $q_{\text{id}} = [1, 0, 0, 0]^T$.
- **Quaternion multiplication** ($p \otimes q$):
  $$p \otimes q = \begin{bmatrix} p_w q_w - \mathbf{p}_v \cdot \mathbf{q}_v \\ p_w \mathbf{q}_v + q_w \mathbf{p}_v + \mathbf{p}_v \times \mathbf{q}_v \end{bmatrix}$$
- **Conjugate / Inverse (unit quaternion):** $q^* = q^{-1} = [w, -\mathbf{v}]^T$.

### 2.1 Attitude Representation (`q` rotates Inertial $\to$ Body)

The spacecraft attitude quaternion $q \equiv q_{BI}$ represents the **coordinate transformation from Inertial (ECI) to Body** frame. For any physical 3-vector whose coordinates are $\mathbf{x}_I$ in ECI and $\mathbf{x}_B$ in Body:

- **Inertial $\to$ Body coordinate transform:**
  $$[0, \mathbf{x}_B] = q^* \otimes [0, \mathbf{x}_I] \otimes q, \qquad \mathbf{x}_B = C_{BI}(q)\,\mathbf{x}_I$$
- **Body $\to$ Inertial coordinate transform:**
  $$[0, \mathbf{x}_I] = q \otimes [0, \mathbf{x}_B] \otimes q^*, \qquad \mathbf{x}_I = C_{BI}(q)^T\,\mathbf{x}_B$$
- **Direction Cosine Matrix (DCM) $C_{BI}(q)$:**
  $$C_{BI}(q) = (w^2 - \|\mathbf{v}\|^2) I_3 + 2\mathbf{v}\mathbf{v}^T - 2w[\mathbf{v}]_\times$$
  where the skew-symmetric cross-product matrix is:
  $$[\mathbf{v}]_\times = \begin{bmatrix} 0 & -v_z & v_y \\ v_z & 0 & -v_x \\ -v_y & v_x & 0 \end{bmatrix}$$
- **Composition:** Given $q_{BA}$ ($A \to B$) and $q_{CB}$ ($B \to C$):
  $$q_{CA} = q_{BA} \otimes q_{CB} \iff C_{CA}(q_{CA}) = C_{CB}(q_{CB})\, C_{BA}(q_{BA})$$
- **Attitude kinematics:**
  $$\dot{q}_{BI} = \frac{1}{2}\, q_{BI} \otimes [0, \boldsymbol{\omega}_{BI}^B]$$
  where $\boldsymbol{\omega}_{BI}^B$ is the angular velocity of the Body frame with respect to the Inertial frame, expressed in the Body frame.
- **Error quaternion (for pointing control & MEKF):** Given current attitude $q$ ($I \to B$) and desired attitude $q_d$ ($I \to D$), the attitude error quaternion rotating $D \to B$ is:
  $$q_e = q_d^* \otimes q$$
  Shortest-path sign convention is always enforced on $q_e$: if $q_{e,w} < 0$, negate $q_e \leftarrow -q_e$ so that $q_{e,w} \ge 0$ and the rotation angle lies in $[0, \pi]$.
  With this convention, small positive body rotation $+\delta\boldsymbol{\theta}$ away from $q_d$ yields $q_{e,\text{vec}} \approx +\frac{1}{2}\delta\boldsymbol{\theta}$, so the PD feedback law $\boldsymbol{\tau} = -K_p \mathbf{q}_{e,\text{vec}} - K_d \boldsymbol{\omega}_e$ produces a restoring torque.
- **Sign handling:** $q$ and $-q$ represent the identical physical orientation ($\mathrm{SO}(3)$ double cover). `normalize(q)` preserves the current sign to avoid discontinuities during integration; `canonicalize(q)` explicitly flips sign if $q_w < 0$.
- **Euler angles (utility/display only):** Intrinsic **ZYX** (3-2-1: yaw $\psi$, pitch $\theta$, roll $\phi$), where $C_{BI} = R_x(\phi) R_y(\theta) R_z(\psi)$.

---

## 3. Reference Frames

1. **ECI (J2000 / GCRF):**
   - Origin: Earth center of mass.
   - $+X$: Mean vernal equinox at J2000.0.
   - $+Z$: Mean celestial north pole at J2000.0.
   - $+Y$: $+Z \times +X$ (right-handed).
2. **TEME (True Equator Mean Equinox):**
   - Native output frame of SGP4.
   - Explicitly transformed to ECI (J2000) via precession/nutation/equation-of-equinoxes, and to ECEF via Greenwich Mean Sidereal Time (GMST) rotation $R_z(\theta_{\text{GMST}})$.
3. **ECEF (ITRF / WGS-84):**
   - Origin: Earth center of mass, co-rotating with Earth.
   - $+X$: Intersection of equator and IERS reference (Greenwich) meridian.
   - $+Z$: Earth spin axis (north).
   - $+Y$: $+Z \times +X$.
   - Geodetic coordinates $(\phi, \lambda, h)$ use the **WGS-84** ellipsoid ($a = 6378137.0\text{ m}$, $f = 1/298.257223563$).
   - Orbit `alt_km` in Keplerian config specifies mean altitude above equatorial radius $R_\oplus = 6378.137\text{ km}$, i.e., $a = R_\oplus + \text{alt\_km} \times 1000\text{ m}$.
4. **LVLH (Local Vertical Local Horizontal):**
   - Origin: Spacecraft center of mass.
   - $+\hat{z}_{\text{LVLH}}$: **Nadir**, $-\mathbf{r}_{\text{ECI}} / \|\mathbf{r}_{\text{ECI}}\|$.
   - $+\hat{y}_{\text{LVLH}}$: **Negative orbit normal**, $-(\mathbf{r}_{\text{ECI}} \times \mathbf{v}_{\text{ECI}}) / \|\mathbf{r}_{\text{ECI}} \times \mathbf{v}_{\text{ECI}}\|$.
   - $+\hat{x}_{\text{LVLH}}$: Completes right-handed triad, $\hat{y}_{\text{LVLH}} \times \hat{z}_{\text{LVLH}}$ (roughly along-track / velocity direction for low-eccentricity orbits).
5. **Body Frame:**
   - Origin: Spacecraft center of mass (origin of `spacecraft.inertia_kgm2`).
   - Right-handed axes fixed to spacecraft structure; sensor mountings, wheel axes, magnetorquer dipoles, and `cg_offset_m` (vector from geometric center/CP to CG) are all expressed in Body frame.

---

## 4. Rigid-Body & Wheel Dynamics Convention

- **Total spacecraft inertia $J$** (`spacecraft.inertia_kgm2`, $3\times 3$ SPD in Body frame): includes the spacecraft bus and the locked reaction wheels.
- **Wheel momentum $\mathbf{h}_w$:** Total reaction-wheel angular momentum expressed in the **Body frame**:
  $$\mathbf{h}_w = \sum_{i=1}^{N} h_{w,i}\, \hat{\mathbf{a}}_i = A\,\mathbf{h}_{w,\text{wheels}} \in \mathbb{R}^3$$
  where $\hat{\mathbf{a}}_i \in \mathbb{R}^3$ ($\|\hat{\mathbf{a}}_i\|_2 = 1$) is the spin axis of wheel $i$ in the Body frame.
- **Motor torque $\boldsymbol{\tau}_w$:** Torque applied **by the motor onto the wheels** (positive accelerates wheel spin momentum):
  $$\dot{\mathbf{h}}_w = \boldsymbol{\tau}_w$$
  By Newton's third law, the reaction torque exerted by the wheels onto the spacecraft body is $-\boldsymbol{\tau}_w$:
  $$J\dot{\boldsymbol{\omega}} = -\boldsymbol{\omega} \times (J\boldsymbol{\omega} + \mathbf{h}_w) - \boldsymbol{\tau}_w + \boldsymbol{\tau}_{\text{mtq}} + \boldsymbol{\tau}_{\text{dist}}$$
- **Magnetorquer torque:** $\boldsymbol{\tau}_{\text{mtq}} = \mathbf{m} \times \mathbf{B}_B$, where $\mathbf{m}$ is commanded/actual dipole in Body frame ($\text{A}\cdot\text{m}^2$) and $\mathbf{B}_B = C_{BI}(q)\,\mathbf{B}_I$ is geomagnetic field in Body frame ($\text{T}$).

---

## 5. Truth / Estimate Separation

- `TruthState` holds the true physical state (`t_s`, `q`, `omega_rad_s`, `h_w_Nms`, `r_eci_m`, `v_eci_m_s`, `b_eci_T`, `sun_eci`, `eclipse_frac`, etc.).
- `Estimate` holds ONLY estimated/measured state and health/telemetry flags (`t_s`, `q`, `omega_rad_s`, `bias_rad_s`, `P`, `valid`, `sun_visible`, `mag_valid`, `gyro_valid`, `h_w_Nms`, `wheel_saturated`).
- **Controllers, momentum dumpers, and the mode manager accept ONLY `Estimate` (never `TruthState`).** This boundary is enforced statically by `mypy` type annotations and verified by unit tests.

---

## 6. Determinism & Config Discipline

- All stochastic components (sensor noise, Monte Carlo dispersions, initial perturbations) accept an explicit `numpy.random.Generator` seeded from `sim.seed`. No module-level or global RNG (`np.random.seed`, `np.random.randn`, `random.*`) is permitted.
- No hardcoded physical tuning constants or magic numbers in code; all physical and algorithmic parameters reside in the pydantic-validated configuration (`adcs_sim/config/schema.py`).
