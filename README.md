# `adcs-sim` — Open-Source CubeSat ADCS Simulator

`adcs-sim` is a deterministic, config-driven Python simulator for 1U–6U CubeSat Attitude Determination and Control Systems (ADCS), modeling the complete closed loop from orbital mechanics, environmental disturbances, noisy sensors, and multiplicative extended Kalman filtering (MEKF) through autonomous mode switching (`DETUMBLE` → `SUN_ACQUIRE` → `NADIR_POINT` / `SAFE`), reaction-wheel and magnetorquer actuation, pre-simulation hardware feasibility checks, and parallel Monte Carlo dispersion analysis.

---

## Quickstart (3 Commands)

```bash
pip install -e ".[dev]"
adcs-sim validate presets/3U.yaml
adcs-sim run presets/3U.yaml --out-dir results/3U_exit
```

Outputs saved to `results/3U_exit/`: `feasibility.md`, `report.md`, `telemetry.csv`, `attitude_rates.png`, `actuators.png`, `earth_orbit_3d.png`, and the offline interactive 3D viewer `earth_orbit_3d.html`.

---

## Architecture

Every control law and `ModeManager` receives only `Estimate` (never `TruthState`), enforcing strict truth/estimation separation across the closed loop.

```mermaid
flowchart LR
    Env["Orbit, IGRF-style MagField, Sun, Eclipse"] --> Truth["6-DOF Rigid Body Truth (RK4)"]
    Env --> Sensors["Gyro, Magnetometer, Sun Sensor + Faults"]
    Sensors --> MEKF["MEKF / TRIAD / QUEST (Estimate Only)"]
    MEKF --> ModeMgr["ModeManager (DETUMBLE / SUN_ACQUIRE / NADIR_POINT / SAFE)"]
    ModeMgr --> Bdot["B-dot Detumble"]
    ModeMgr --> Point["PD / LQR Eigenaxis Pointing"]
    ModeMgr --> Dump["Hysteresis Momentum Dump"]
    Bdot --> Alloc["Wheel & Magnetorquer Allocation"]
    Point --> Alloc
    Dump --> Alloc
    Alloc --> Act["Reaction Wheels + Magnetorquers"]
    Act --> Truth
    Env --> Dist["Gravity-Gradient, Aero Drag, SRP, Residual Dipole"]
    Dist --> Truth
```

---

## Validation Plot Gallery

### 1. Closed-Loop 3U Mission (`DETUMBLE` → `SUN_ACQUIRE` → `NADIR_POINT`)
![3U 3D Earth Orbit & Attitude](docs/images/3u_earth_orbit_3d.png)
![3U Attitude & Angular Rates](docs/images/3u_attitude_rates.png)
![3U Actuators & Momentum](docs/images/3u_actuators.png)

### 2. B-Dot Detumble & 12-Orbit Secular Momentum Dumping
![B-dot Detumble 3U](docs/images/phase4_detumble_3U.png)
![12-Orbit Momentum Dump Comparison](docs/images/phase7_momentum_dump.png)

### 3. Independent DOP853 Reaction-Wheel Feedback Cross-Validation
![DOP853 Cross-Validation](docs/images/phase10_cross_validation.png)

---

## Sample 3U Mission & Pre-Simulation Feasibility Report

Observed output from `adcs-sim run presets/3U.yaml --out-dir results/3U_exit`:

- **Final Mode:** `NADIR_POINT` (2 transitions)
- **Nadir Settling Time:** `3940.0 s` (`0.694 orbits`)
- **Nadir Pointing Error (95th percentile / RMS):** `2.537°` / `3.813°`
- **MEKF Estimation RMS Error:** `0.188°`
- **Peak Wheel Momentum:** `0.611 mN·m·s` (`3.1%` of `20.0 mN·m·s`)
- **Magnetorquer Active Duty Fraction:** `31.3%`

| Feasibility Check | Computed Value | Margin / Threshold | Status |
|---|---|---|---|
| Orbit Period | `5677.0 s` (`94.62 min`) | Info | `PASS` |
| Slew Agility | `11.9 s` (max rate `25.63 deg/s`) | `<= 180.0 s` for `90 deg` | `PASS` |
| Momentum Capacity | `57.44 orbits` (avg dist `5.49e-08 N*m`) | `>= 2.0 orbits` | `PASS` |
| B-dot Detumble Time | `0.70 orbits` | `<= 1.40 orbits` | `PASS` |
| Torquer Disturbance Margin | `61.1x` | `>= 2.0x` | `PASS` |
| Control / Sample Rate Ratio | `104.7x` | `>= 5.0x` | `PASS` |

---

## CLI & Configuration Reference

### CLI Commands (`adcs-sim`)

| Command | Description | Key Options |
|---|---|---|
| `adcs-sim validate <cfg>` | Validate YAML schema and physical constraints | Accepts `presets/{1U,2U,3U,6U}.yaml` |
| `adcs-sim feasibility <cfg>` | Run analytical hardware & sizing checks (`feasibility.md`) | `--out-dir`, `-o` |
| `adcs-sim run <cfg>` | Run feasibility + full closed-loop simulation + 2D/3D plots + `earth_orbit_3d.html` + `report.md` | `--out-dir`, `-o` |
| `adcs-sim viz3d <cfg>` | Run closed-loop simulation and export 3D Earth PNG + interactive HTML5 viewer | `--out-dir`, `-o` |
| `adcs-sim montecarlo <cfg>` | Run parallel Monte Carlo dispersion sweep & histograms | `--runs`/`-n`, `--workers`/`-w`, `--out-dir`/`-o` |
| `adcs-sim new-config <out>` | Copy a starter preset (`1U`, `2U`, `3U`, `6U`) | `--preset`/`-p` |

### Top-Level YAML Config Sections (`adcs_sim/config/schema.py`)

All numeric parameters use explicit SI or degree unit suffixes (`_kg`, `_Nm`, `_Nms`, `_Am2`, `_deg_s`, `_s`, `_hz`, `_km`, `_deg`). Top-level keys in `AdcsConfig`:

- `spacecraft`: mass, principal/full inertia tensor, dimensions, CG offset, drag/SRP coefficients, residual dipole.
- `orbit`: Keplerian (`alt_km`, `inc_deg`, `raan_deg`, `ecc`, `argp_deg`, `ta_deg`) or SGP4 TLE propagation, plus UTC epoch.
- `wheels`: configuration (`orthogonal3` or `pyramid4`), max torque/momentum, wheel inertia, Coulomb/viscous friction, motor lag.
- `magnetorquers`: per-axis max dipole, sample/actuate/settle duty timing, quantization bits.
- `sensors`: gyroscope (ARW, RRW, bias, misalignment, noise), 3-axis magnetometer, coarse/fine sun sensors.
- `initial_state`: initial attitude quaternion/Euler and initial angular velocity.
- `estimation`: MEKF initial covariances, process/measurement noise covariances, eclipse fallback behavior.
- `control`: B-dot gain, pointing gains (`pd` or `lqr`), `max_slew_rate_deg_s` eigenaxis clamp, momentum dump deadbands.
- `modes`: `DETUMBLE`/`SUN_ACQUIRE`/`NADIR_POINT`/`SAFE` thresholds, dwell timers, fault timeouts.
- `environment`, `sim`, `feasibility`, `montecarlo`: disturbance toggles, `dt_s`, `duration_orbits`, `seed`, sizing margins, dispersion bounds.

See [docs/conventions.md](docs/conventions.md) for frame definitions, scalar-first Hamilton `[w, x, y, z]` quaternion conventions, and sign rules, and [docs/theory.md](docs/theory.md) for derivations.

---

## Limitations (What Is NOT Modeled)

To keep simulation runtime interactive in pure Python while maintaining high core ADCS fidelity, the following effects are intentionally **not** modeled in `v0.1.0`:

1. **Flexible Structure & Slosh:** Rigid-body Euler dynamics only; deployable solar-array modal vibration, boom flexing, and propellant slosh are omitted.
2. **Higher-Order Gravity & Geopotential Fields:** Orbital propagation uses analytical Keplerian/J2 or SGP4 TLEs rather than full EGM2008 spherical harmonics or multi-body lunar/solar perturbations; magnetic field uses a tilted/IGRF-parameterized dipole model without high-degree (`n > 1`) crustal anomalies.
3. **Self-Shadowing & Panel-Level Radiation Geometry:** Aerodynamic drag and SRP use a single box/effective-area model per axis without CAD ray-tracing, Earth infrared/albedo radiation pressure, or deployable self-shadowing.
4. **High-Frequency Power/Thermal Electronics:** Magnetorquer PWM switching harmonics, reaction-wheel tachometer quantization deadbands below sample rate, thermal drift of sensor biases over orbit temperature cycles, and EPS bus voltage droop are simplified or omitted.
5. **External Proprietary Cross-Validation Binaries:** Reference comparisons use published AIAA 2006-6753 `tcppver.out` SGP4 vectors, an independent `scipy.integrate.solve_ivp(method="DOP853")` closed-loop RW simulation (`tests/data/basilisk_rw_feedback_ref.csv`), and closed-form cylindrical eclipse geometry; Basilisk C++, GMAT, and STK executables are not bundled or invoked.

---

## Interactive Examples & Contributing

- Jupyter walkthrough: [examples/quickstart.ipynb](examples/quickstart.ipynb)
- Streamlit dashboard: `streamlit run examples/streamlit_app.py` (requires optional `streamlit` install)
- Development & PR rules: [CONTRIBUTING.md](CONTRIBUTING.md)
- License: [LICENSE](LICENSE) (MIT) | Citation: [CITATION.cff](CITATION.cff)
