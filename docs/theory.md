# ADCS Simulator — Theoretical Foundations & Equations

This document derives and records the mathematical models implemented in each phase of `adcs_sim`, along with modeling assumptions and primary references. All symbols adhere to [docs/conventions.md](conventions.md).

---

## Phase 0 — Core Mathematics & Numerical Integration

### 0.1 Hamilton Quaternions (`adcs_sim/core/quaternion.py`)

A unit quaternion $q \in \mathbb{S}^3 \subset \mathbb{R}^4$ is stored scalar-first:
$$q = \begin{bmatrix} w \\ \mathbf{v} \end{bmatrix} = \begin{bmatrix} q_w \\ q_x \\ q_y \\ q_z \end{bmatrix}, \qquad \|q\|_2 = \sqrt{w^2 + \|\mathbf{v}\|_2^2} = 1$$

#### Quaternion Multiplication & Conjugate
Given $p = [p_w, \mathbf{p}_v]^T$ and $q = [q_w, \mathbf{q}_v]^T$, the Hamilton product is:
$$p \otimes q = \begin{bmatrix} p_w q_w - \mathbf{p}_v \cdot \mathbf{q}_v \\ p_w \mathbf{q}_v + q_w \mathbf{p}_v + \mathbf{p}_v \times \mathbf{q}_v \end{bmatrix}$$
The conjugate is $q^* = [w, -\mathbf{v}]^T$. For unit quaternions, $q^{-1} = q^*$.

#### Coordinate Frame Rotation (`Inertial` $\to$ `Body`)
Let $q \equiv q_{BI}$ parameterize the transformation from Inertial (ECI) coordinates $\mathbf{x}_I \in \mathbb{R}^3$ to Body coordinates $\mathbf{x}_B \in \mathbb{R}^3$:
$$[0, \mathbf{x}_B] = q^* \otimes [0, \mathbf{x}_I] \otimes q, \qquad [0, \mathbf{x}_I] = q \otimes [0, \mathbf{x}_B] \otimes q^*$$
In matrix form $\mathbf{x}_B = C_{BI}(q)\,\mathbf{x}_I$:
$$C_{BI}(q) = (w^2 - \|\mathbf{v}\|^2) I_3 + 2\mathbf{v}\mathbf{v}^T - 2w[\mathbf{v}]_\times$$
where $[\mathbf{v}]_\times$ is the skew-symmetric cross-product matrix of $\mathbf{v}$.

#### DCM $\to$ Quaternion (Shepperd's Method)
To avoid division by zero near $\operatorname{tr}(C) = -1$, Shepperd's algorithm selects the largest of the four diagonal quantities:
$$d_0 = \operatorname{tr}(C), \quad d_1 = C_{00}, \quad d_2 = C_{11}, \quad d_3 = C_{22}$$
- If $d_0$ is largest: $w = \frac{1}{2}\sqrt{1 + \operatorname{tr}(C)}$, and $\mathbf{v} = \frac{1}{4w} [C_{21} - C_{12},\; C_{02} - C_{20},\; C_{10} - C_{01}]^T$ (with sign chosen to match $C_{BI}(q) = (w^2 - \|\mathbf{v}\|^2)I + 2\mathbf{v}\mathbf{v}^T - 2w[\mathbf{v}]_\times$, i.e., $C_{21} - C_{12} = -4 w v_x \implies v_x = \frac{C_{12} - C_{21}}{4w}$).
- If $d_i$ ($i \in \{1, 2, 3\}$) is largest: solve for $v_i = \frac{1}{2}\sqrt{1 + 2 C_{ii} - \operatorname{tr}(C)}$ first and recover the remaining components from symmetric/skew combinations of off-diagonal entries.

The result is normalized and canonicalized ($w \ge 0$).

#### Axis-Angle & Intrinsic ZYX Euler Angles
- **Axis-angle** $(\hat{\mathbf{e}}, \theta)$ with $\theta \in [0, \pi]$:
  $$q = \begin{bmatrix} \cos(\theta/2) \\ \hat{\mathbf{e}}\sin(\theta/2) \end{bmatrix}$$
  Inverse mapping canonicalizes $q$ ($w \ge 0$) so $\theta = 2 \operatorname{atan2}(\|\mathbf{v}\|, w) \in [0, \pi]$ and $\hat{\mathbf{e}} = \mathbf{v} / \|\mathbf{v}\|$ (with fallback $\hat{\mathbf{e}} = [1, 0, 0]^T$ when $\theta = 0$).
- **Intrinsic ZYX (3-2-1) Euler angles** $(\psi, \theta, \phi)$ (yaw, pitch, roll) satisfy:
  $$C_{BI} = R_x(\phi)\, R_y(\theta)\, R_z(\psi) \iff q_{BI} = q_z(\psi) \otimes q_y(\theta) \otimes q_x(\phi)$$

#### Attitude Kinematics & Error Quaternion
- **Kinematics:**
  $$\dot{q}_{BI} = \frac{1}{2}\, q_{BI} \otimes \begin{bmatrix} 0 \\ \boldsymbol{\omega}_{BI}^B \end{bmatrix}$$
  where $\boldsymbol{\omega}_{BI}^B$ is the angular velocity of Body relative to Inertial expressed in Body coordinates.
- **Error quaternion** between current attitude $q$ ($I \to B$) and desired/reference attitude $q_d$ ($I \to D$):
  $$q_e = q_d^* \otimes q$$
  Shortest-path sign handling flips $q_e \leftarrow -q_e$ whenever $q_{e,w} < 0$, ensuring $q_{e,w} \ge 0$ and rotation error angle $\in [0, \pi]$.

### 0.2 Classical 4th-Order Runge–Kutta with Manifold Projection (`adcs_sim/core/integrator.py`)

For an autonomous or non-autonomous ODE $\dot{\mathbf{y}} = \mathbf{f}(t, \mathbf{y})$ with fixed step $h = \Delta t$:
$$\begin{aligned}
\mathbf{k}_1 &= \mathbf{f}(t_n, \mathbf{y}_n) \\
\mathbf{k}_2 &= \mathbf{f}(t_n + \tfrac{h}{2}, \mathbf{y}_n + \tfrac{h}{2}\mathbf{k}_1) \\
\mathbf{k}_3 &= \mathbf{f}(t_n + \tfrac{h}{2}, \mathbf{y}_n + \tfrac{h}{2}\mathbf{k}_2) \\
\mathbf{k}_4 &= \mathbf{f}(t_n + h, \mathbf{y}_n + h\mathbf{k}_3) \\
\tilde{\mathbf{y}}_{n+1} &= \mathbf{y}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)
\end{aligned}$$
Because RK4 is a linear-space method and does not strictly preserve quadratic invariants ($\|q\|_2^2 = 1$) beyond $O(h^5)$ local truncation error, an optional post-step manifold projection normalizes quaternion state slices:
$$q_{n+1} = \frac{\tilde{q}_{n+1}}{\|\tilde{q}_{n+1}\|_2}$$
keeping the attitude on $\mathbb{S}^3$ while preserving 4th-order global accuracy $O(h^4)$.

#### Assumptions
- Step size $h$ is small relative to the fastest rigid-body nutation or control dynamics ($\|\boldsymbol{\omega}\| h \ll 1$).
- Quaternion sign continuity is preserved during integration (`normalize` without forced sign flip).

#### References
1. F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, 2014, Ch. 2–3.
2. S. W. Shepperd, "Quaternion from rotation matrix," *Journal of Guidance and Control*, vol. 1, no. 3, pp. 223–224, 1978.
3. E. Hairer, S. P. Nørsett, and G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, Springer, 1993.


---

## Phase 1 — Rigid-Body Plant with Reaction Wheels

### 1.1 Rotational Equations of Motion (`adcs_sim/dynamics/rigid_body.py`)

Let $J \in \mathbb{R}^{3\times 3}$ be the total symmetric positive-definite spacecraft inertia tensor about the center of mass expressed in the Body frame (including the axial and transverse inertias of all reaction wheels), $\boldsymbol{\omega} \equiv \boldsymbol{\omega}_{BI}^B \in \mathbb{R}^3$ the Body angular velocity relative to Inertial in Body coordinates ($\text{rad/s}$), and $\mathbf{h}_w \in \mathbb{R}^3$ the total angular momentum of the reaction wheel assembly expressed in the Body frame ($\text{N}\cdot\text{m}\cdot\text{s}$).

The total angular momentum in the Body frame is:
$$\mathbf{H}_B = J\boldsymbol{\omega} + \mathbf{h}_w$$
Applying Euler's equation in the rotating Body frame gives the coupled state equations on state $\mathbf{x} = [q^T, \boldsymbol{\omega}^T, \mathbf{h}_w^T]^T \in \mathbb{R}^{10}$:
$$\begin{aligned}
\dot{q} &= \frac{1}{2}\, q \otimes \begin{bmatrix} 0 \\ \boldsymbol{\omega} \end{bmatrix} \\
J\dot{\boldsymbol{\omega}} &= -\boldsymbol{\omega} \times (J\boldsymbol{\omega} + \mathbf{h}_w) - \boldsymbol{\tau}_w + \boldsymbol{\tau}_{\text{mtq}} + \boldsymbol{\tau}_{\text{dist}} \\
\dot{\mathbf{h}}_w &= \boldsymbol{\tau}_w
\end{aligned}$$
where:
- $\boldsymbol{\tau}_w \in \mathbb{R}^3$ is the net torque applied **to** the reaction wheels (so $-\boldsymbol{\tau}_w$ acts on the spacecraft bus),
- $\boldsymbol{\tau}_{\text{mtq}} \in \mathbb{R}^3$ is the external magnetorquer torque in Body frame ($\text{N}\cdot\text{m}$),
- $\boldsymbol{\tau}_{\text{dist}} \in \mathbb{R}^3$ is the sum of external environmental disturbance torques in Body frame ($\text{N}\cdot\text{m}$).

### 1.2 Invariants & Stability

1. **Inertial Angular Momentum Conservation:**
   Transforming $\mathbf{H}_B$ to Inertial frame yields $\mathbf{H}_I = C_{IB}(q)(J\boldsymbol{\omega} + \mathbf{h}_w)$. Differentiating via the transport theorem ($\dot{C}_{IB} = C_{IB}[\boldsymbol{\omega}]_\times$):
   $$\dot{\mathbf{H}}_I = C_{IB}(q)\big(\boldsymbol{\omega} \times (J\boldsymbol{\omega} + \mathbf{h}_w) + J\dot{\boldsymbol{\omega}} + \dot{\mathbf{h}}_w\big) = C_{IB}(q)(\boldsymbol{\tau}_{\text{mtq}} + \boldsymbol{\tau}_{\text{dist}})$$
   Thus, whenever external torques vanish ($\boldsymbol{\tau}_{\text{mtq}} = \boldsymbol{\tau}_{\text{dist}} = \mathbf{0}$), $\mathbf{H}_I$ is conserved regardless of internal wheel torques $\boldsymbol{\tau}_w$.
2. **Rotational Kinetic Energy Conservation:**
   With $T_{\text{rot}} = \frac{1}{2}\boldsymbol{\omega}^T J \boldsymbol{\omega}$, when $\boldsymbol{\tau}_w = \boldsymbol{\tau}_{\text{mtq}} = \boldsymbol{\tau}_{\text{dist}} = \mathbf{0}$:
   $$\dot{T}_{\text{rot}} = \boldsymbol{\omega}^T J \dot{\boldsymbol{\omega}} = -\boldsymbol{\omega}^T\big(\boldsymbol{\omega} \times (J\boldsymbol{\omega} + \mathbf{h}_w)\big) = 0$$
3. **Intermediate-Axis (Dzhanibekov) Instability:**
   For principal inertias $I_1 < I_2 < I_3$ and torque-free motion ($\mathbf{h}_w = \mathbf{0}$), linearizing small perturbations around steady spin $\Omega$ on principal axis $k$ yields characteristic exponent $\lambda^2 = -\Omega^2 \frac{(I_k - I_i)(I_k - I_j)}{I_i I_j}$. Spin is Lyapunov-stable about $I_1$ (min) and $I_3$ (max) ($\lambda^2 < 0$), and exponentially unstable with periodic $180^\circ$ flips about $I_2$ (intermediate, $\lambda^2 > 0$).

#### Assumptions
- Spacecraft is modeled as a rigid main bus carrying rigid symmetric rotors whose centers of mass remain fixed relative to the bus.
- Fuel slosh and flexible structural appendages are neglected.

#### References
1. F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, 2014, Ch. 3.
2. P. C. Hughes, *Spacecraft Attitude Dynamics*, Dover, 2004, Ch. 2–4.


---

## Phase 2 — Space Environment & External Disturbances

### 2.1 Time & Frame Transformations (`adcs_sim/core/time.py`, `adcs_sim/core/frames.py`)
- **Julian Date & GMST:** UTC calendar dates convert to Julian Date $\mathrm{JD}_{\text{UTC}}$ via Vallado Alg. 14; Greenwich Mean Sidereal Time $\theta_{\text{GMST}}$ uses the IAU-1982 cubic polynomial in $T_{\text{UT1}} = (\mathrm{JD} - 2451545.0)/36525.0$:
  $$C_{\text{ECEF},\text{ECI}} = R_z(\theta_{\text{GMST}})$$
- **TEME $\to$ ECI (J2000):** SGP4 outputs in TEME are explicitly transformed via equation of the equinoxes $R_z(-\Delta\psi\cos\epsilon_{\text{true}})$, IAU-1980 leading nutation $R_x(-\epsilon_0)R_z(\Delta\psi)R_x(\epsilon_{\text{true}})$, and IAU-1976 precession $R_z(\zeta_A)R_y(-\theta_A)R_z(z_A)$.
- **WGS-84 Geodetic:** Iterative Bowring/ellipsoid inversion with $a = 6378137.0\text{ m}$, $f = 1/298.257223563$.
- **LVLH Frame:** Per `docs/conventions.md`, $\hat{\mathbf{z}}_{\text{LVLH}} = -\hat{\mathbf{r}}$, $\hat{\mathbf{y}}_{\text{LVLH}} = -\hat{\mathbf{h}}$, $\hat{\mathbf{x}}_{\text{LVLH}} = \hat{\mathbf{y}}_{\text{LVLH}} \times \hat{\mathbf{z}}_{\text{LVLH}}$, with LVLH angular rate $\boldsymbol{\omega}_{\text{LVLH/ECI}}^{\text{LVLH}} = [0, -\|\mathbf{r}\times\mathbf{v}\| / r^2, 0]^T$.

### 2.2 Orbit Propagation (`adcs_sim/environment/orbit.py`)
- **Keplerian + $J_2$ (Cowell RK4):**
  $$\ddot{\mathbf{r}} = -\frac{\mu}{r^3}\mathbf{r} + \frac{3}{2}\frac{J_2\mu R_E^2}{r^5}\begin{bmatrix} x(5z^2/r^2 - 1) \\ y(5z^2/r^2 - 1) \\ z(5z^2/r^2 - 3) \end{bmatrix}$$
  integrated with RK4 sub-steps ($\Delta t_{\text{sub}} \le 5\text{ s}$). Two-body period is $T = 2\pi\sqrt{a^3/\mu}$.
- **SGP4:** Propagates TLE via `sgp4.api.Satrec` in TEME, then transforms explicitly to ECI (J2000).

### 2.3 Geomagnetic Field (`adcs_sim/environment/magfield.py`)
- **Tilted Dipole:** Degree-1 IGRF-14 dipole $\mathbf{M}_{\text{ECEF}} = R_E^3[g_1^1, h_1^1, g_1^0]^T \times 10^{-9}\;\text{T}\cdot\text{m}^3$:
  $$\mathbf{B}_{\text{ECEF}} = \frac{3(\mathbf{M}_{\text{ECEF}}\cdot\hat{\mathbf{r}})\hat{\mathbf{r}} - \mathbf{M}_{\text{ECEF}}}{r^3}$$
- **IGRF:** Evaluates IGRF-14 via `ppigrf` in ENU ($\text{nT}$), converts to NED $\to$ ECEF $\to$ ECI $\to$ Body via truth $q_{BI}$.

### 2.4 Solar Ephemeris & Eclipse (`adcs_sim/environment/sun.py`, `eclipse.py`)
- **Sun Ephemeris:** Low-precision analytical solar longitude/obliquity (Vallado Alg. 29, $\sim 0.01^\circ$ accuracy).
- **Eclipse Fraction $\nu \in [0, 1]$:**
  - *Cylindrical:* $\nu = 0$ if $\mathbf{r}\cdot\hat{\mathbf{s}} < 0$ and $\|\mathbf{r} - (\mathbf{r}\cdot\hat{\mathbf{s}})\hat{\mathbf{s}}\| < R_E$, else $1$.
  - *Conical:* Overlapping apparent solar disk ($a = \arcsin(R_\odot/d_s)$) and Earth disk ($b = \arcsin(R_E/r)$) separated by $c = \arccos(-\hat{\mathbf{r}}\cdot\hat{\mathbf{s}}_{sc})$.
  - *500 km / $97.4^\circ$ SSO Eclipse Range vs. $\beta$-angle:* For circular $h = 500\text{ km}$ ($R_E/a \approx 0.9273$, critical $|\beta^*| = \arcsin(R_E/a) \approx 68.02^\circ$), the cylindrical eclipse fraction varies smoothly from $37.8\%$ at $\beta = 0^\circ$ (noon-midnight SSO), through $\approx 35.8\%$ at $|\beta| = 30^\circ$ ($\approx 10{:}00$ LTAN/LTDN), down to $0\%$ for $|\beta| \ge 68.02^\circ$ (dawn-dusk).

### 2.5 External Disturbance Torques (`adcs_sim/dynamics/disturbances.py`)
$$\begin{aligned}
\boldsymbol{\tau}_{gg} &= \frac{3\mu}{r^3}\left(\hat{\mathbf{r}}_B \times J\hat{\mathbf{r}}_B\right) \\
\boldsymbol{\tau}_{\text{aero}} &= (-\mathbf{r}_{\text{cg}}) \times \left(-\frac{1}{2}\rho\|\mathbf{v}_{\text{rel}, B}\|\mathbf{v}_{\text{rel}, B}\, C_d A\right), \quad \mathbf{v}_{\text{rel}, I} = \mathbf{v}_I - \boldsymbol{\omega}_\oplus \times \mathbf{r}_I \\
\boldsymbol{\tau}_{\text{srp}} &= (-\mathbf{r}_{\text{cg}}) \times \left(-\nu\, P_{\text{srp}}\left(\frac{1\,\text{AU}}{r_\odot}\right)^2 C_R A\, \hat{\mathbf{s}}_B\right) \\
\boldsymbol{\tau}_{\text{mag,res}} &= \mathbf{m}_{\text{res}} \times \mathbf{B}_B
\end{aligned}$$

#### Assumptions
- Aerodynamic and SRP torques use a constant reference projected area $A$ and fixed CP-to-CG lever arm $-\mathbf{r}_{\text{cg}}$ (flat-plate effective model; facet-by-facet panel summation is out of scope).
- `nrlmsise_lite` models thermospheric solar-cycle scaling analytically above $120\text{ km}$ around Vallado's Table 8-4 exponential atmosphere rather than calling the full empirical NRLMSISE-00 Fortran library.
- GMST neglects sub-arcsecond polar motion ($x_p, y_p$) and UT1$-$UTC ($\le 0.9\text{ s}$).

#### References
1. D. A. Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed., Microcosm Press, 2013, Ch. 3, 5, 8.
2. D. A. Vallado et al., "Revisiting Spacetrack Report #3," *AIAA 2006-6753*, 2006.
3. O. Montenbruck and E. Gill, *Satellite Orbits*, Springer, 2000, Ch. 3.


---

## Phase 3 — Sensors, Actuators, and Torque Allocation

### 3.1 Gyroscope & Allan Variance (`adcs_sim/sensors/gyro.py`, `adcs_sim/analysis/allan.py`)
The discrete-time rate measurement at sample period $\Delta t = 1/f_s$ ($\text{s}$) is:
$$\tilde{\boldsymbol{\omega}}_k = \operatorname{quant}\!\left(\boldsymbol{\omega}_k + \mathbf{b}_k + \frac{\sigma_v}{\sqrt{\Delta t}}\,\boldsymbol{\eta}_{v,k}\right), \qquad \mathbf{b}_{k+1} = \mathbf{b}_k + \sigma_u\sqrt{\Delta t}\,\boldsymbol{\eta}_{u,k}$$
where $\boldsymbol{\eta}_{v,k}, \boldsymbol{\eta}_{u,k} \sim \mathcal{N}(\mathbf{0}, I_3)$, $\sigma_v$ is Angle Random Walk ($\text{rad}/\sqrt{\text{s}}$), and $\sigma_u$ is Rate Random Walk ($\text{rad}/\text{s}^{3/2}$).

Using integrated angle $\theta_k = \Delta t \sum_{i=0}^{k-1} \tilde{\omega}_i$ at cluster time $\tau = m\Delta t$, overlapping Allan variance is:
$$\sigma_A^2(\tau) = \frac{1}{2\tau^2(N - 2m)} \sum_{k=0}^{N-2m-1} (\theta_{k+2m} - 2\theta_{k+m} + \theta_k)^2 = \frac{\sigma_v^2}{\tau} + \frac{\sigma_u^2 \tau}{3}$$
allowing weighted least-squares recovery of $(\sigma_v, \sigma_u)$ from the $\tau^{-1}$ and $\tau^{+1}$ asymptotes.

### 3.2 Magnetometer & Sun Sensor (`magnetometer.py`, `sunsensor.py`)
- **Magnetometer:** Outside the magnetorquer actuation window (`mtq_active == False`),
  $$\tilde{\mathbf{B}}_k = M_{\text{soft}}\,\mathbf{B}_{\text{true}, B} + \mathbf{b}_{\text{hard}} + \mathcal{N}(\mathbf{0}, \sigma_B^2 I_3)$$
  During magnetorquer firing (`t_s % T_cyc < T_act + T_settle`), the magnetometer is blanked (`valid = False`) to prevent coil-field corruption.
- **Sun Sensor:** In sunlight ($\nu > 0.05$), selects the mounting head $\hat{\mathbf{n}}_i$ minimizing off-boresight angle $\theta_i = \arccos(\hat{\mathbf{n}}_i \cdot \hat{\mathbf{s}}_B) \le \frac{1}{2}\text{FOV}$, and applies orthogonal angular noise $\sigma_{\text{tot}} = \sqrt{\sigma_{\text{noise}}^2 + \sigma_{\text{albedo}}^2}$. Outputs zero and `valid = False` in eclipse or when outside all head FOVs.

### 3.3 Reaction Wheels, Magnetorquers, and Allocation (`actuators/`)
- **Reaction Wheel Cluster:** $N$ wheels with spin axes $A_w \in \mathbb{R}^{3\times N}$:
  - Torque saturation: $\tau_{\text{cmd, sat}, i} = \operatorname{clip}(\tau_{\text{cmd}, i}, -\tau_{\max}, +\tau_{\max})$.
  - Motor lag: $\tau_{\text{em}, i}(t + \Delta t) = e^{-\Delta t/\tau_m}\tau_{\text{em}, i}(t) + (1 - e^{-\Delta t/\tau_m})\tau_{\text{cmd, sat}, i}$.
  - Bearing friction: $\tau_{\text{fric}, i} = \tau_c \tanh(\Omega_i / \Omega_{\epsilon}) + b_v \Omega_i$, $\Omega_i = h_i / I_w$.
  - Momentum clamp: $h_i \in [-h_{\max}, +h_{\max}]$, yielding body torque $\boldsymbol{\tau}_{w,B} = A_w \boldsymbol{\tau}_{\text{eff}}$ and $\mathbf{h}_{w,B} = A_w \mathbf{h}$.
- **Torque Allocation:** To achieve desired bus torque $\boldsymbol{\tau}_{\text{bus, cmd}} = -A_{\text{eff}}\boldsymbol{\tau}_w$:
  $$\boldsymbol{\tau}_w = -A_{\text{eff}}^+ \boldsymbol{\tau}_{\text{bus, cmd}} + k_{\text{null}}\left(I - A_{\text{eff}}^+ A_{\text{eff}}\right)(\mathbf{h}_{\text{bias}} - \mathbf{h}_{\text{active}})$$
  with failed wheels masked out of $A_{\text{eff}}$.
- **Magnetorquer:** Direction-preserving or per-axis dipole saturation $|\mathbf{m}| \le \mathbf{m}_{\max}$, optional PWM quantization, duty-cycle windowing, and $\boldsymbol{\tau}_{\text{mtq}} = \mathbf{m} \times \mathbf{B}_B$.

#### Assumptions
- Gyro white noise and bias walk are statistically independent across axes.
- Sun sensor albedo error is modeled as an additive isotropic orthogonal angular perturbation rather than a directional Earth-limb brightness integral.
- Wheel motor electrical dynamics are modeled as a single first-order lag with unmodeled back-EMF speed roll-off below `max_momentum_Nms`.

#### References
1. IEEE Std 952-1997, *IEEE Standard Specification Format Guide and Test Procedure for Single-Axis Interferometric Fiber Optic Gyros*, Annex C (Allan Variance).
2. F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, 2014, Ch. 4 & 7.


---

## Phase 4 — Detumble Control (B-dot)

### 4.1 Filtered B-dot Law (`adcs_sim/control/bdot.py`)
Let $\tilde{\mathbf{B}}_k$ be the latest valid (non-blanked) magnetometer measurement at time $t_k$. Across consecutive valid samples separated by $\Delta t_m = t_k - t_{k-1} > 0$, a first-order low-pass filtered derivative is updated with time constant $\tau_f = \text{filter\_tau\_s}$:
$$\dot{\mathbf{B}}_{\text{filt}, k} = (1 - \alpha)\,\dot{\mathbf{B}}_{\text{filt}, k-1} + \alpha\,\frac{\tilde{\mathbf{B}}_k - \tilde{\mathbf{B}}_{k-1}}{\Delta t_m}, \qquad \alpha = \frac{\Delta t_m}{\tau_f + \Delta t_m}$$
During magnetorquer actuation (`mtq_active == True`, magnetometer blanked), $\tilde{\mathbf{B}}$ is unavailable (`None`) and the controller holds the previous $\dot{\mathbf{B}}_{\text{filt}}$ and dipole command (zero-order hold) so blanking does not inject spikes into the derivative filter.

The commanded magnetic dipole is:
$$\mathbf{m}_{\text{cmd}} = \operatorname{sat}\!\left(-k_{\text{bdot}}\,\dot{\mathbf{B}}_{\text{filt}},\; \mathbf{m}_{\max}\right)$$
For $\|\boldsymbol{\omega}\| \gg \omega_{\text{orb}}$, $\dot{\mathbf{B}}_B \approx -\boldsymbol{\omega} \times \mathbf{B}_B$, producing dissipative torque $\boldsymbol{\tau}_{\text{mtq}} = \mathbf{m}_{\text{cmd}} \times \mathbf{B}_B \approx -k_{\text{bdot}}\left(\|\mathbf{B}_B\|^2 I_3 - \mathbf{B}_B\mathbf{B}_B^T\right)\boldsymbol{\omega}$ with $\boldsymbol{\omega}^T\boldsymbol{\tau}_{\text{mtq}} \le 0$.

### 4.2 Auto-Suggested Gain (Avanzini & Giulietti, 2012)
When `control.detumble.k_bdot_Am2_s_T` is omitted (`null`), the simulator computes:
$$k_{\text{AG}} = \frac{4\pi}{T_{\text{orb}}}\left(1 + \sin\xi\right)\lambda_{\min}(J) \quad [\text{N}\cdot\text{m}\cdot\text{s}], \qquad k_{\text{bdot}} = \frac{k_{\text{AG}}}{B_{\text{ref}}^2} \quad \left[\frac{\text{A}\cdot\text{m}^2\cdot\text{s}}{\text{T}}\right]$$
where $T_{\text{orb}} = 2\pi\sqrt{a^3/\mu}$, $\xi$ is the orbital inclination relative to the geomagnetic equator (approximated by orbit inclination $i$), $\lambda_{\min}(J)$ is the smallest principal moment of inertia, and $B_{\text{ref}} = B_{0,\text{eq}}(R_E/a)^3$ is the nominal equatorial dipole field at semi-major axis $a$.

#### Assumptions
- During detumble, reaction wheels are held at zero speed ($\boldsymbol{\tau}_w = \mathbf{0}$) and only magnetorquers actuate.
- Direction-preserving dipole scaling ($\mathbf{m}/\|\mathbf{m}/\mathbf{m}_{\max}\|_\infty$) preserves dissipative alignment when any axis saturates.

#### References
1. G. Avanzini and F. Giulietti, "Magnetic detumbling of a rigid spacecraft," *Journal of Guidance, Control, and Dynamics*, vol. 35, no. 4, pp. 1326–1334, 2012.
2. M. Lovera, "Magnetic spacecraft attitude control," *Control Systems Magazine*, 2015.


---

## Phase 5 — Attitude Determination (TRIAD, QUEST, MEKF)

### 5.1 Deterministic Two-Vector TRIAD (`adcs_sim/estimation/triad.py`)
Given primary unit vector pair $(\mathbf{b}_1, \mathbf{r}_1)$ (Sun) and secondary pair $(\mathbf{b}_2, \mathbf{r}_2)$ (Magnetic field) satisfying $\|\mathbf{r}_1 \times \mathbf{r}_2\| > \sin\theta_{\min}$:
$$\mathbf{t}_{1,I} = \mathbf{r}_1, \quad \mathbf{t}_{2,I} = \frac{\mathbf{r}_1 \times \mathbf{r}_2}{\|\mathbf{r}_1 \times \mathbf{r}_2\|}, \quad \mathbf{t}_{3,I} = \mathbf{t}_{1,I} \times \mathbf{t}_{2,I}$$
and analogously $T_B = [\mathbf{t}_{1,B}\;\mathbf{t}_{2,B}\;\mathbf{t}_{3,B}]$, yielding $C_{BI} = T_B T_I^T$ and $q_{BI} = \text{dcm\_to\_quat}(C_{BI})$.

### 5.2 Wahba's Problem: Davenport $q$-Method & QUEST (`adcs_sim/estimation/quest.py`)
Maximizing Wahba's gain $g(C_{BI}) = \sum_k w_k \mathbf{b}_k^T C_{BI} \mathbf{r}_k = q_{BI}^T K q_{BI}$ with attitude profile matrix $B = \sum_k w_k \mathbf{b}_k \mathbf{r}_k^T$, $S = B + B^T$, $\sigma = \operatorname{tr}(B)$, and $\mathbf{z} = \sum_k w_k(\mathbf{b}_k \times \mathbf{r}_k)$ (matching $C_{BI}(q) = (w^2 - \|\mathbf{v}\|^2)I + 2\mathbf{v}\mathbf{v}^T - 2w[\mathbf{v}]_\times$):
$$K = \begin{bmatrix} \sigma & \mathbf{z}^T \\ \mathbf{z} & S - \sigma I_3 \end{bmatrix}, \qquad K q_{BI} = \lambda_{\max} q_{BI}$$
- **Davenport $q$-method:** extracts the eigenvector of $K$ associated with $\lambda_{\max}$.
- **QUEST:** solves $\det(K - \lambda I_4) = 0$ via Newton–Raphson from $\lambda_0 = \sum w_k$, then computes Gibbs vector $\mathbf{p} = ((\lambda + \sigma)I_3 - S)^{-1}\mathbf{z}$ and $q_{BI} \propto [1, \mathbf{p}^T]^T$ (falling back to Davenport eigen-decomposition near $180^\circ$ rotations).

### 5.3 6-State Multiplicative EKF (`adcs_sim/estimation/mekf.py`)
Error parameterization $q = \hat{q} \otimes \delta q(\delta\boldsymbol{\theta})$ ($C_{BI}(q) \approx (I_3 - [\delta\boldsymbol{\theta}]_\times)C_{BI}(\hat{q})$) and gyro bias error $\delta\mathbf{b} = \mathbf{b}_{\text{true}} - \hat{\mathbf{b}}$, with state error $\delta\mathbf{x} = [\delta\boldsymbol{\theta}^T, \delta\mathbf{b}^T]^T \in \mathbb{R}^6$:

- **Propagation** using bias-corrected gyro rate $\hat{\boldsymbol{\omega}} = \tilde{\boldsymbol{\omega}} - \hat{\mathbf{b}}$:
  $$F = \begin{bmatrix} -[\hat{\boldsymbol{\omega}}]_\times & -I_3 \\ 0_{3\times 3} & 0_{3\times 3} \end{bmatrix}, \qquad \Phi = e^{F\Delta t}, \qquad P_{k|k-1} = \Phi P_{k-1} \Phi^T + Q_d$$
  where $Q_d$ uses Farrenkopf's discrete process covariance in terms of gyro ARW $\sigma_v$ and RRW $\sigma_u$:
  $$Q_{d,11} = \left(\sigma_v^2 \Delta t + \tfrac{1}{3}\sigma_u^2 \Delta t^3\right) I_3, \quad Q_{d,12} = -\tfrac{1}{2}\sigma_u^2 \Delta t^2 I_3, \quad Q_{d,22} = \sigma_u^2 \Delta t I_3$$
- **Measurement Updates:**
  - *Magnetometer (3-DOF):* $\boldsymbol{\nu} = \mathbf{B}_{\text{cal}} - \hat{\mathbf{B}}_B$, $H = [[\hat{\mathbf{B}}_B]_\times,\; 0_{3\times 3}]$, $R = \sigma_B^2 M_{\text{soft}}^{-1} M_{\text{soft}}^{-T}$.
  - *Sun sensor (2-DOF tangent-plane):* Using orthonormal basis $U \in \mathbb{R}^{2\times 3} \perp \hat{\mathbf{s}}_B$, $\boldsymbol{\nu}_{2D} = U(\tilde{\mathbf{s}}_B - \hat{\mathbf{s}}_B)$, $H_{2D} = U[[\hat{\mathbf{s}}_B]_\times,\; 0_{3\times 3}]$, $R_{2D} = \sigma_{\text{sun}}^2 I_2$.
- **Chi-Square NIS Gate, Joseph Update & Reset:**
  $$\text{NIS} = \boldsymbol{\nu}^T S^{-1} \boldsymbol{\nu} \le \chi^2_{d, \alpha}, \qquad S = H P H^T + R$$
  $$K = P H^T S^{-1}, \quad \Delta\mathbf{x} = K\boldsymbol{\nu}, \quad P^+ = (I - KH)P(I - KH)^T + K R K^T$$
  followed by multiplicative reset $\hat{q} \leftarrow \hat{q} \otimes \delta q(\delta\hat{\boldsymbol{\theta}})$, $\hat{\mathbf{b}} \leftarrow \hat{\mathbf{b}} + \delta\hat{\mathbf{b}}$, and covariance projection $P \leftarrow \Gamma P^+ \Gamma^T$ with $\Gamma = \operatorname{diag}(I_3 - \frac{1}{2}[\delta\hat{\boldsymbol{\theta}}]_\times,\; I_3)$.

#### Assumptions
- Small attitude errors between filter updates ($\|\delta\boldsymbol{\theta}\| \ll 1\text{ rad}$) justify the first-order MEKF linearization.
- Inertial reference vectors ($\mathbf{B}_I, \hat{\mathbf{s}}_I$) are assumed known from onboard orbit/ephemeris models.

#### References
1. F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, 2014, Ch. 5–6.
2. M. D. Shuster and S. D. Oh, "Three-axis attitude determination from vector observations," *Journal of Guidance and Control*, vol. 4, no. 1, pp. 70–77, 1981.
3. E. J. Lefferts, F. L. Markley, and M. D. Shuster, "Kalman filtering for spacecraft attitude estimation," *Journal of Guidance, Control, and Dynamics*, vol. 5, no. 5, pp. 417–429, 1982.


---

## Phase 6 — Three-Axis Pointing Control (PD, LQR, References)

### 6.1 Quaternion-Error PD & Feedforward (`adcs_sim/control/pd_pointing.py`)
Given estimated attitude $\hat{q}_{BI}$ and reference $q_{\text{ref}}$, the shortest-path error quaternion is $q_e = \text{canonicalize}(q_{\text{ref}}^* \otimes \hat{q}_{BI})$ with vector part $\mathbf{q}_{e,\text{vec}} \approx \frac{1}{2}\boldsymbol{\theta}_e$ for small angle error $\boldsymbol{\theta}_e$. Mapping the reference angular rate $\boldsymbol{\omega}_{\text{ref}}^R$ into the Body frame via $\boldsymbol{\omega}_{\text{ref},B} = C_{BR}(q_e)\boldsymbol{\omega}_{\text{ref}}^R$, the rate error is $\boldsymbol{\omega}_e = \hat{\boldsymbol{\omega}} - \boldsymbol{\omega}_{\text{ref},B}$.

The bus control torque command is:
$$\boldsymbol{\tau}_{\text{bus, cmd}} = -K_p \mathbf{q}_{e,\text{vec}} - K_d \boldsymbol{\omega}_e + \boldsymbol{\tau}_{\text{ff}}$$
with inertia-scaled gains:
$$K_p = 2\,\omega_n^2 J, \qquad K_d = 2\,\zeta\,\omega_n J$$
where the factor of $2$ in $K_p$ compensates $\mathbf{q}_{e,\text{vec}} \approx \frac{1}{2}\boldsymbol{\theta}_e$ so that the closed-loop linearized error dynamics $\ddot{\boldsymbol{\theta}}_e + 2\zeta\omega_n\dot{\boldsymbol{\theta}}_e + \omega_n^2\boldsymbol{\theta}_e = \mathbf{0}$ exhibit exact natural frequency $\omega_n$ and damping ratio $\zeta$ per axis.

When `use_gyroscopic_ff` is enabled:
$$\boldsymbol{\tau}_{\text{ff}} = \hat{\boldsymbol{\omega}} \times (J\hat{\boldsymbol{\omega}} + \hat{\mathbf{h}}_w) + J\!\left(-\boldsymbol{\omega}_e \times \boldsymbol{\omega}_{\text{ref}, B} + C_{BR}(q_e)\dot{\boldsymbol{\omega}}_{\text{ref}}^R\right)$$

### 6.2 LQR Controller (`adcs_sim/control/lqr.py`)
Linearizing $\dot{\boldsymbol{\theta}}_e = \boldsymbol{\omega}_e$ and $J\dot{\boldsymbol{\omega}}_e = \boldsymbol{\tau}_{\text{fb}}$ gives:
$$A = \begin{bmatrix} 0_{3\times 3} & I_3 \\ 0_{3\times 3} & 0_{3\times 3} \end{bmatrix}, \qquad B = \begin{bmatrix} 0_{3\times 3} \\ J^{-1} \end{bmatrix}$$
Solving the continuous algebraic Riccati equation $A^T P + P A - P B R^{-1} B^T P + Q = 0$ with $Q = \operatorname{diag}(q_{\text{att}} I_3, q_{\text{rate}} I_3)$ and $R = r_{\tau} I_3$ yields $K_{\text{lqr}} = R^{-1} B^T P$ and $\boldsymbol{\tau}_{\text{bus, cmd}} = -K_{\text{lqr}}[2\mathbf{q}_{e,\text{vec}}^T,\; \boldsymbol{\omega}_e^T]^T + \boldsymbol{\tau}_{\text{ff}}$.

### 6.3 Reference Generators (`adcs_sim/control/references.py`)
- **Sun-pointing:** Aligns `sun_boresight_body` $\to \hat{\mathbf{s}}_B$ via the minimum-angle rotation from $\hat{q}$ (zero commanded spin around the Sun line).
- **Nadir (LVLH):** Constructs $C_{\text{ref}, I} = C_{B,\text{LVLH}}\, C_{\text{LVLH}, I}$ aligning `nadir_axis_body` $\to +\hat{\mathbf{z}}_{\text{LVLH}}$ and `ram_axis_body` $\to +\hat{\mathbf{x}}_{\text{LVLH}}$, with orbit-rate feedforward $\boldsymbol{\omega}_{\text{ref}} = C_{B,\text{LVLH}}[0, -\|\mathbf{r}\times\mathbf{v}\|/r^2, 0]^T$.

#### Assumptions
- Anti-windup back-calculation prevents integral windup when reaction wheels saturate; pure PD mode (`ki = 0`) eliminates overshoot amplification on torque-limited slews.
- Attitude references assume smooth orbital motion ($\dot{\boldsymbol{\omega}}_{\text{ref}} \approx \mathbf{0}$ for near-circular LEO).

#### References
1. B. Wie, *Space Vehicle Dynamics and Control*, 2nd ed., AIAA, 2008, Ch. 7.
2. F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, 2014, Ch. 7.


---

## Phase 7 — Reaction-Wheel Momentum Management

### 7.1 Cross-Product Momentum Dumping Law (`adcs_sim/control/momentum_dump.py`)
Given measured wheel angular momentum $\hat{\mathbf{h}}_w$ in the Body frame and reference momentum $\mathbf{h}_{\text{ref}}$ ($\mathbf{h}_{\text{err}} = \hat{\mathbf{h}}_w - \mathbf{h}_{\text{ref}}$), the magnetorquer dipole command is:
$$\mathbf{m}_{\text{cmd}} = \operatorname{sat}\!\left(\frac{k_{\text{dump}}}{\|\mathbf{B}\|^2}\,(\mathbf{h}_{\text{err}} \times \mathbf{B}),\; \mathbf{m}_{\max}\right)$$
where $\mathbf{B}$ is the latest valid (non-blanked) Body-frame geomagnetic field measurement ($\text{T}$) and $k_{\text{dump}} > 0$ ($\text{s}^{-1}$).

### 7.2 Instantaneous Uncontrollable Axis & Orbital Unloading
The resulting magnetic torque on the spacecraft bus is:
$$\boldsymbol{\tau}_{\text{mtq}} = \mathbf{m} \times \mathbf{B} = -k_{\text{dump}}\left(I_3 - \hat{\mathbf{b}}\hat{\mathbf{b}}^T\right)\mathbf{h}_{\text{err}} = -k_{\text{dump}}\,\mathbf{h}_{\text{err}, \perp}$$
Because $\boldsymbol{\tau}_{\text{mtq}} \cdot \mathbf{B} \equiv 0$, **the momentum component instantaneously parallel to $\mathbf{B}$ is uncontrollable** at any single instant. Full three-axis momentum unloading requires orbital motion in an inclined orbit so that $\hat{\mathbf{b}}(t)$ sweeps out $\mathbb{R}^3$ over each orbit.

### 7.3 Hysteresis & Magnetometer Blanking
To avoid chattering and continuous coil power draw, dumping engages when $\max_i |h_{w,i}| / h_{\max} \ge \text{on\_frac}$ (or $\|\mathbf{h}_{\text{err}}\|/h_{\max} \ge \text{on\_frac}$) and remains active until it falls below $\text{off\_frac}$. When active, magnetorquer firing blanks the magnetometer during `actuate_ms`, so `step_momentum_dump` updates $\mathbf{B}$ exclusively from valid quiet `sample_ms` windows and holds the dipole command across each actuation window.

#### Assumptions
- When reaction wheels hold attitude steady ($\dot{\boldsymbol{\omega}} \approx \mathbf{0}$), $\dot{\mathbf{h}}_w \approx \boldsymbol{\tau}_{\text{mtq}} + \boldsymbol{\tau}_{\text{dist}}$, so $-\boldsymbol{\tau}_{\text{mtq}}$ counteracts secular momentum buildup without needing explicit wheel-controller feed-through.
- Inclined LEO orbits ($i \neq 0^\circ$) provide full 3-axis magnetic controllability averaged over an orbit; near-equatorial orbits exhibit reduced out-of-plane unloading authority.

#### References
1. F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, 2014, Ch. 7.4.
2. J. R. Wertz (ed.), *Spacecraft Attitude Determination and Control*, Kluwer, 1978, Ch. 19.


---

## Phase 8 — Flight Mode Management & Closed-Loop Architecture

### 8.1 Mode Transition Diagram (`adcs_sim/control/mode_manager.py`)

```mermaid
stateDiagram-v2
    [*] --> DETUMBLE
    DETUMBLE --> SUN_ACQUIRE : "|omega_hat| < detumble_exit_deg_s for dwell_s & est.valid"
    SUN_ACQUIRE --> NADIR_POINT : "sun_err < sun_acq_err_deg & |omega_hat| < sun_acq_rate_deg_s for dwell_s"
    DETUMBLE --> SAFE : "battery_low | gyro_fault | wheel_fault"
    SUN_ACQUIRE --> SAFE : "fault | |omega_hat| > detumble_reenter_deg_s | sat_timeout | cov_timeout"
    NADIR_POINT --> SAFE : "fault | |omega_hat| > detumble_reenter_deg_s | sat_timeout | cov_timeout"
    SAFE --> DETUMBLE : "faults cleared for safe_reenter_dwell_s & (high rate or !est.valid)"
    SAFE --> SUN_ACQUIRE : "faults cleared for safe_reenter_dwell_s & low rate & est.valid"
```

### 8.2 Explicit State Transition Table

| Current Mode | Target Mode | Guard Condition (evaluated on `Estimate` & `HealthFlags` only) | Dwell / Hysteresis |
|---|---|---|---|
| Any $\neq$ `SAFE` | `SAFE` | `health.battery_low` or `health.gyro_fault` or `health.wheel_fault` | Immediate |
| `SUN_ACQUIRE` / `NADIR_POINT` | `SAFE` | $\|\hat{\boldsymbol{\omega}}\| > \text{detumble\_reenter\_deg\_s}$ | Hysteresis ($\text{reenter} > \text{exit}$) |
| `SUN_ACQUIRE` / `NADIR_POINT` | `SAFE` | `estimate.wheel_saturated` continuous | $\ge \text{wheel\_sat\_timeout\_s}$ |
| `SUN_ACQUIRE` / `NADIR_POINT` | `SAFE` | `!estimate.valid` or $\sqrt{\operatorname{tr}(P_{\theta\theta})} > \text{max\_att\_cov\_deg}$ | $\ge \text{sensor\_dropout\_timeout\_s}$ |
| `DETUMBLE` | `SUN_ACQUIRE` | $\|\hat{\boldsymbol{\omega}}\| < \text{detumble\_exit\_deg\_s}$, `estimate.valid`, healthy | $\ge \text{dwell\_s}$ |
| `SUN_ACQUIRE` | `NADIR_POINT` | `sun_valid`, $\theta_{\text{sun}} < \text{sun\_acq\_err\_deg}$, $\|\hat{\boldsymbol{\omega}}\| < \text{sun\_acq\_rate\_deg\_s}$ | $\ge \text{dwell\_s}$ |
| `SAFE` | `DETUMBLE` | Faults cleared and ($\|\hat{\boldsymbol{\omega}}\| \ge \text{detumble\_exit\_deg\_s}$ or `!estimate.valid`) | $\ge \text{safe\_reenter\_dwell\_s}$ |
| `SAFE` | `SUN_ACQUIRE` | Faults cleared and $\|\hat{\boldsymbol{\omega}}\| < \text{detumble\_exit\_deg\_s}$ and `estimate.valid` | $\ge \text{safe\_reenter\_dwell\_s}$ |

#### Assumptions
- During `DETUMBLE` and `SAFE`, magnetorquers run B-dot damping while reaction wheels command gentle braking toward zero speed.
- During `SUN_ACQUIRE` and `NADIR_POINT`, reaction wheels control 3-axis attitude while magnetorquers perform hysteresis momentum dumping.

#### References
1. F. L. Markley and J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and Control*, Springer, 2014, Ch. 7.
2. ECSS-E-ST-60-30C, *Space Engineering — Satellite Attitude and Orbit Control System (AOCS) Requirements*.


---

## Phase 9 — Feasibility Sizing, Monte Carlo Dispersions, and CLI

### 9.1 Pre-Simulation Feasibility Analysis (`adcs_sim/analysis/feasibility.py`)
Given $I_{\max} = \lambda_{\max}(J)$ and minimum singular value $\sigma_{\min}(A_w)$ of the wheel spin-axis matrix:
- **Guaranteed 3-axis wheel capability:** $\tau_{\text{bus},\max} = \sigma_{\min}(A_w)\,\tau_{\max}$, $h_{\text{bus},\max} = \sigma_{\min}(A_w)\,h_{\max}$.
- **Slew agility:** Max rate $\omega_{\max} = h_{\text{bus},\max}/I_{\max}$; minimum bang-bang/trapezoidal slew time for angle $\theta_{\text{slew}}$:
  $$t_{\min} = \begin{cases} 2\sqrt{\frac{\theta_{\text{slew}} I_{\max}}{\tau_{\text{bus},\max}}}, & \theta_{\text{slew}} \le \frac{\omega_{\max}^2 I_{\max}}{\tau_{\text{bus},\max}} \\ \frac{\theta_{\text{slew}}}{\omega_{\max}} + \frac{\omega_{\max} I_{\max}}{\tau_{\text{bus},\max}}, & \text{otherwise} \end{cases}$$
- **Momentum saturation horizon:** Orbit-averaged disturbance torque $\bar{\tau}_{\text{dist}}$ across $N=36$ orbital samples gives $\Delta H_{\text{orb}} = \bar{\tau}_{\text{dist}} T_{\text{orb}}$ and saturation horizon $N_{\text{sat}} = h_{\text{bus},\max} / \Delta H_{\text{orb}}$ orbits.
- **Estimated detumble duration:** Using duty cycle $\eta = T_{\text{act}} / (T_{\text{act}} + T_{\text{settle}} + T_{\text{samp}})$ and $\bar{\tau}_{\text{det}} \approx \frac{1}{2}\eta m_{\min} \bar{B}$, $N_{\text{det}} \approx \frac{I_{\max}(\|\boldsymbol{\omega}_0\| - \omega_{\text{exit}})}{\bar{\tau}_{\text{det}}\,T_{\text{orb}}}$.
- **Control Nyquist sanity:** $f_{\text{ctrl}} / (\omega_n / 2\pi) \ge \text{min\_bw\_ratio}$.

### 9.2 Monte Carlo Dispersions (`adcs_sim/analysis/montecarlo.py`)
Parallel worker processes disperse initial attitude (isotropic $\mathbb{S}^3$), initial tumble $\|\boldsymbol{\omega}_0\| \in [\omega_{\min}, \omega_{\max}]$, principal inertias ($\pm \text{inertia\_rel\_err}$, clamping $I_1+I_2 > I_3$), CG offset, residual dipole, and epoch, reporting pass/fail rates against final `NADIR_POINT`, $95\text{th}$-percentile pointing error, and peak wheel momentum capacity.

#### Assumptions
- Feasibility calculations use conservative worst-case principal inertia $I_{\max}$ and minimum wheel cluster singular value $\sigma_{\min}(A_w)$.

#### References
1. W. J. Larson and J. R. Wertz, *Space Mission Analysis and Design (SMAD)*, 3rd ed., Microcosm, 1999, Ch. 11.


---

## Phase 10 — Independent Cross-Validation

To verify end-to-end physics and reference conventions against independent formulations without external proprietary binaries:
1. **Orbital Ephemeris (`tests/data/vallado_sgp4_6251_ref.csv`):** Propagated NORAD `06251` states match published AIAA 2006-6753 `tcppver.out` TEME position and velocity tables.
2. **Closed-Loop 3-Axis Reaction-Wheel Attitude Stabilization (`tests/data/basilisk_rw_feedback_ref.csv`):** An independent continuous-time adaptive Dormand-Prince (`scipy.integrate.solve_ivp`, `method="DOP853"`, `rtol=1e-11`, `atol=1e-13`) rigid-body + PD + gyroscopic feedforward + saturated orthogonal wheel plant is compared against `adcs-sim`'s discrete 50 Hz RK4 + `step_pd_pointing` + `allocate_wheel_torques` + `step_reaction_wheels` loop over a 60 s slew from $\mathbf{q}_0 = [0.85, -0.30, 0.35, 0.25]$ and $\boldsymbol{\omega}_0 = [0.08, -0.05, 0.06]\,\text{rad/s}$.
3. **Cylindrical Eclipse Fraction:** Simulated single-orbit average shadow fraction over 720 orbital samples is checked against the closed-form spherical-Earth $\beta$-angle eclipse formula:
   $$f_{\text{eclipse}} = \frac{1}{\pi}\arccos\!\left(\frac{\sqrt{1 - (R_\oplus / a)^2}}{\cos\beta}\right)$$

#### References
1. D. A. Vallado et al., *Revisiting Spacetrack Report #3*, AIAA 2006-6753, 2006.
2. J. R. Dormand and P. J. Prince, *A family of embedded Runge-Kutta formulae*, J. Comput. Appl. Math., 1980.


---

## 3D Earth Orbit & Attitude Visualization (`adcs_sim/analysis/viz3d.py`)

- **ECI Globe & Terminator Illumination:** Earth is rendered in ECI coordinates with equatorial radius $R_\oplus = 6378.137\,\text{km}$ (`OrbitalConstants.re_earth_m`) and surface shading modulated by $\hat{\mathbf{n}}(\phi,\lambda)\cdot\hat{\mathbf{s}}_{\text{ECI}}$ so daylit and shadow hemispheres align with eclipse crossings along the 3D orbit.
- **Body-to-ECI Triad & Cuboid Aspect Recovery:** Body axes and CubeSat faces rotate via $\mathbf{v}_{\text{ECI}} = \mathbf{q}\otimes[0,\mathbf{v}_B]\otimes\mathbf{q}^*$ (`quat_rotate_vec_inv`), and visual cuboid dimensions $(L_x, L_y, L_z)$ are recovered directly from diagonal inertia elements $(I_x, I_y, I_z)$ and mass $M$:
  $$L_x = \sqrt{\frac{6}{M}(I_y + I_z - I_x)}, \quad L_y = \sqrt{\frac{6}{M}(I_x + I_z - I_y)}, \quad L_z = \sqrt{\frac{6}{M}(I_x + I_y - I_z)}$$
  normalized by $\max(L_x, L_y, L_z)$.
