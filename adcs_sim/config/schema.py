"""Pydantic v2 configuration schema and YAML loader for adcs_sim.

Every dimensional field carries an explicit unit suffix in its name.
Physical and algorithmic parameters reside here rather than as code constants.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_WGS84_EQUATORIAL_RADIUS_KM: float = 6378.137
_MIN_PERIGEE_ALT_KM: float = 100.0
_SYMMETRY_ATOL: float = 1e-10
_UNIT_VEC_TOL: float = 1e-9
_ORTHO_TOL: float = 1e-6
_DET_TOL: float = 1e-6
_TLE_LINE_LEN: int = 69


def _normalize_vec3(values: list[float], field_name: str) -> list[float]:
    if len(values) != 3:
        raise ValueError(f"{field_name} must have length 3, got {len(values)}.")
    arr = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm <= _UNIT_VEC_TOL:
        raise ValueError(f"{field_name} must be a non-zero 3-vector.")
    return [float(x) for x in (arr / norm)]


def _tle_checksum_valid(line: str) -> bool:
    if len(line) != _TLE_LINE_LEN or not line[-1].isdigit():
        return False
    total = 0
    for ch in line[:-1]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return (total % 10) == int(line[-1])


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SpacecraftConfig(_StrictModel):
    """Spacecraft mass properties, geometry, aerodynamic/SRP coefficients, and residual dipole."""

    name: str = Field(default="CubeSat", min_length=1)
    mass_kg: float = Field(gt=0.0)
    inertia_kgm2: list[list[float]]
    cg_offset_m: list[float] = Field(min_length=3, max_length=3)
    area_m2: float = Field(gt=0.0)
    cd: float = Field(gt=0.0, le=4.0)
    cr: float = Field(ge=1.0, le=2.0)
    residual_dipole_Am2: list[float] = Field(min_length=3, max_length=3)

    @field_validator("inertia_kgm2")
    @classmethod
    def _validate_inertia(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != 3 or any(len(row) != 3 for row in value):
            raise ValueError("spacecraft.inertia_kgm2 must be a 3x3 matrix.")
        mat = np.asarray(value, dtype=np.float64)
        if not np.all(np.isfinite(mat)):
            raise ValueError("spacecraft.inertia_kgm2 contains non-finite values.")
        if not np.allclose(mat, mat.T, atol=_SYMMETRY_ATOL, rtol=0.0):
            raise ValueError("spacecraft.inertia_kgm2 must be symmetric within 1e-10.")
        sym = 0.5 * (mat + mat.T)
        eigvals = np.linalg.eigvalsh(sym)
        if np.any(eigvals <= 0.0):
            raise ValueError(
                f"spacecraft.inertia_kgm2 must be positive-definite (eigenvalues={eigvals})."
            )
        i1, i2, i3 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
        if i1 + i2 <= i3:
            raise ValueError(
                "spacecraft.inertia_kgm2 violates principal-moment triangle inequality "
                f"(I1 + I2 <= I3: {i1:.6g} + {i2:.6g} <= {i3:.6g})."
            )
        return [[float(x) for x in row] for row in sym]


class KeplerianOrbitConfig(_StrictModel):
    """Classical Keplerian orbit parameters at simulation start epoch."""

    alt_km: float = Field(gt=100.0, lt=50000.0)
    inc_deg: float = Field(ge=0.0, le=180.0)
    raan_deg: float = Field(ge=0.0, lt=360.0)
    ecc: float = Field(ge=0.0, lt=1.0)
    argp_deg: float = Field(ge=0.0, lt=360.0)
    ta_deg: float = Field(ge=0.0, lt=360.0)

    @model_validator(mode="after")
    def _validate_perigee(self) -> KeplerianOrbitConfig:
        semi_major_km = _WGS84_EQUATORIAL_RADIUS_KM + self.alt_km
        perigee_alt_km = semi_major_km * (1.0 - self.ecc) - _WGS84_EQUATORIAL_RADIUS_KM
        if perigee_alt_km <= _MIN_PERIGEE_ALT_KM:
            raise ValueError(
                f"Orbit perigee altitude {perigee_alt_km:.2f} km must exceed "
                f"{_MIN_PERIGEE_ALT_KM:.0f} km."
            )
        return self


class OrbitConfig(_StrictModel):
    """Mutually exclusive TLE or Keplerian orbit specification."""

    tle: tuple[str, str] | None = None
    keplerian: KeplerianOrbitConfig | None = None

    @field_validator("tle")
    @classmethod
    def _validate_tle(cls, value: tuple[str, str] | None) -> tuple[str, str] | None:
        if value is None:
            return None
        line1, line2 = value[0].strip(), value[1].strip()
        if not line1.startswith("1 ") or not line2.startswith("2 "):
            raise ValueError("TLE lines must begin with '1 ' and '2 '.")
        if not _tle_checksum_valid(line1) or not _tle_checksum_valid(line2):
            raise ValueError("Invalid TLE line length or checksum.")
        if line1[2:7] != line2[2:7]:
            raise ValueError("TLE lines 1 and 2 have mismatched NORAD catalog numbers.")
        return (line1, line2)

    @model_validator(mode="after")
    def _validate_choice(self) -> OrbitConfig:
        if (self.tle is None) == (self.keplerian is None):
            raise ValueError("orbit must specify exactly one of 'tle' or 'keplerian'.")
        return self


class WheelFrictionConfig(_StrictModel):
    """Reaction wheel bearing and viscous friction parameters."""

    coulomb_Nm: float = Field(ge=0.0)
    viscous_Nms: float = Field(ge=0.0)


class WheelsConfig(_StrictModel):
    """Reaction wheel cluster geometry, limits, friction, and motor dynamics."""

    config: Literal["orthogonal3", "pyramid4", "custom_axes"]
    axes: list[list[float]] | None = None
    pyramid_angle_deg: float = Field(default=26.57, gt=0.0, lt=90.0)
    max_torque_Nm: float = Field(gt=0.0)
    max_momentum_Nms: float = Field(gt=0.0)
    inertia_kgm2: float = Field(gt=0.0)
    friction: WheelFrictionConfig
    motor_tau_s: float = Field(ge=0.0)
    null_space_gain_1_s: float = Field(default=0.2, ge=0.0)
    bias_momentum_Nms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_wheels(self) -> WheelsConfig:
        if self.bias_momentum_Nms >= self.max_momentum_Nms:
            raise ValueError(
                "wheels.bias_momentum_Nms must be strictly less than wheels.max_momentum_Nms."
            )
        if self.config == "custom_axes":
            if self.axes is None or len(self.axes) < 3:
                raise ValueError(
                    "wheels.axes must specify at least 3 spin axes when config='custom_axes'."
                )
            norm_axes = [_normalize_vec3(ax, f"wheels.axes[{i}]") for i, ax in enumerate(self.axes)]
            mat = np.asarray(norm_axes, dtype=np.float64).T
            if int(np.linalg.matrix_rank(mat)) < 3:
                raise ValueError("wheels.axes must span R^3 (matrix rank must equal 3).")
            object.__setattr__(self, "axes", norm_axes)
        elif self.axes is not None:
            raise ValueError("wheels.axes may only be set when config='custom_axes'.")
        return self

    @property
    def num_wheels(self) -> int:
        if self.config == "orthogonal3":
            return 3
        if self.config == "pyramid4":
            return 4
        assert self.axes is not None
        return len(self.axes)


class MagnetorquersConfig(_StrictModel):
    """Magnetorquer dipole limits and time-multiplexed actuation/sampling timing."""

    max_dipole_Am2: list[float] = Field(min_length=3, max_length=3)
    actuate_ms: float = Field(gt=0.0)
    sample_ms: float = Field(gt=0.0)
    settle_ms: float = Field(default=0.0, ge=0.0)

    @field_validator("max_dipole_Am2")
    @classmethod
    def _validate_dipole(cls, value: list[float]) -> list[float]:
        if any(val < 0.0 for val in value):
            raise ValueError("magnetorquers.max_dipole_Am2 entries must be non-negative.")
        return value


class GyroConfig(_StrictModel):
    """3-axis MEMS/FOG gyroscope noise, bias walk, quantization, rate, and latency."""

    arw_deg_rt_h: float = Field(ge=0.0)
    rrw_deg_h_rt_h: float = Field(ge=0.0)
    bias_init_deg_h: list[float] = Field(min_length=3, max_length=3)
    quantization_deg_s: float = Field(ge=0.0)
    rate_hz: float = Field(gt=0.0)
    latency_s: float = Field(default=0.0, ge=0.0)


class MagnetometerConfig(_StrictModel):
    """3-axis fluxgate/AMR magnetometer noise, hard-iron bias, soft-iron matrix, rate, latency."""

    noise_uT: float = Field(ge=0.0)
    bias_uT: list[float] = Field(min_length=3, max_length=3)
    soft_iron: list[list[float]]
    rate_hz: float = Field(gt=0.0)
    latency_s: float = Field(default=0.0, ge=0.0)

    @field_validator("soft_iron")
    @classmethod
    def _validate_soft_iron(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != 3 or any(len(row) != 3 for row in value):
            raise ValueError("sensors.mag.soft_iron must be a 3x3 matrix.")
        mat = np.asarray(value, dtype=np.float64)
        if abs(float(np.linalg.det(mat))) <= _DET_TOL:
            raise ValueError("sensors.mag.soft_iron must be invertible (|det| > 1e-6).")
        return [[float(x) for x in row] for row in mat]


class SunSensorConfig(_StrictModel):
    """Sun sensor noise, FOV, albedo error, multi-head mounting boresights, rate, latency."""

    noise_deg: float = Field(ge=0.0)
    fov_deg: float = Field(gt=0.0, le=180.0)
    albedo_err_deg: float = Field(ge=0.0)
    mounting: list[list[float]] = Field(min_length=1)
    rate_hz: float = Field(gt=0.0)
    latency_s: float = Field(default=0.0, ge=0.0)

    @field_validator("mounting")
    @classmethod
    def _validate_mounting(cls, value: list[list[float]]) -> list[list[float]]:
        return [_normalize_vec3(vec, f"sensors.sun.mounting[{i}]") for i, vec in enumerate(value)]


class SensorsConfig(_StrictModel):
    """Sensor suite parameters."""

    gyro: GyroConfig
    mag: MagnetometerConfig
    sun: SunSensorConfig


class InitialStateConfig(_StrictModel):
    """Initial truth attitude quaternion, body rates, and optional wheel momenta."""

    q: list[float] = Field(min_length=4, max_length=4)
    omega_deg_s: list[float] = Field(min_length=3, max_length=3)
    wheel_momentum_Nms: list[float] | None = None

    @field_validator("q")
    @classmethod
    def _validate_q(cls, value: list[float]) -> list[float]:
        arr = np.asarray(value, dtype=np.float64)
        norm = float(np.linalg.norm(arr))
        if norm <= _UNIT_VEC_TOL:
            raise ValueError("initial.q must have non-zero norm.")
        return [float(x) for x in (arr / norm)]


class EstimationConfig(_StrictModel):
    """Attitude determination and MEKF tuning parameters."""

    method: Literal["triad", "quest", "mekf"] = "mekf"
    p0_att_deg: float = Field(default=5.0, gt=0.0)
    p0_bias_deg_h: float = Field(default=20.0, gt=0.0)
    nis_gate_prob: float = Field(default=0.99, gt=0.0, lt=1.0)
    mag_weight: float = Field(default=1.0, gt=0.0)
    sun_weight: float = Field(default=2.0, gt=0.0)
    min_collinearity_deg: float = Field(default=5.0, gt=0.0, lt=45.0)


class DetumbleControlConfig(_StrictModel):
    """B-dot detumble controller parameters."""

    k_bdot_Am2_s_T: float | None = Field(default=None, gt=0.0)
    filter_tau_s: float = Field(gt=0.0)
    direction_preserving_sat: bool = True


class PointingControlConfig(_StrictModel):
    """Pointing controller (PD/LQR) parameters and target body-axis alignment vectors."""

    mode: Literal["pd", "lqr"] = "pd"
    wn_rad_s: float = Field(gt=0.0)
    zeta: float = Field(gt=0.0)
    use_gyroscopic_ff: bool = True
    max_slew_rate_deg_s: float | None = Field(default=None, gt=0.0)
    anti_windup_gain: float = Field(default=1.0, ge=0.0)
    lqr_q_att: float = Field(default=10.0, gt=0.0)
    lqr_q_rate: float = Field(default=1.0, gt=0.0)
    lqr_r_torque: float = Field(default=100.0, gt=0.0)
    sun_boresight_body: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    nadir_axis_body: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    ram_axis_body: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0])

    @model_validator(mode="after")
    def _validate_axes(self) -> PointingControlConfig:
        sun = _normalize_vec3(self.sun_boresight_body, "control.pointing.sun_boresight_body")
        nadir = _normalize_vec3(self.nadir_axis_body, "control.pointing.nadir_axis_body")
        ram = _normalize_vec3(self.ram_axis_body, "control.pointing.ram_axis_body")
        if abs(float(np.dot(nadir, ram))) > _ORTHO_TOL:
            raise ValueError(
                "control.pointing.nadir_axis_body and ram_axis_body must be orthogonal."
            )
        object.__setattr__(self, "sun_boresight_body", sun)
        object.__setattr__(self, "nadir_axis_body", nadir)
        object.__setattr__(self, "ram_axis_body", ram)
        return self


class MomentumDumpConfig(_StrictModel):
    """Magnetorquer momentum-dumping hysteresis and gain parameters."""

    on_frac: float = Field(gt=0.0, le=1.0)
    off_frac: float = Field(ge=0.0, lt=1.0)
    k_dump_1_s: float = Field(gt=0.0)
    h_ref_Nms: list[float] | None = Field(default=None, min_length=3, max_length=3)

    @model_validator(mode="after")
    def _validate_hysteresis(self) -> MomentumDumpConfig:
        if self.off_frac >= self.on_frac:
            raise ValueError("control.dump.off_frac must be strictly less than on_frac.")
        return self


class ControlConfig(_StrictModel):
    """Flight control loop configuration."""

    rate_hz: float = Field(default=2.0, gt=0.0)
    detumble: DetumbleControlConfig
    pointing: PointingControlConfig
    dump: MomentumDumpConfig


class ModesConfig(_StrictModel):
    """Mode manager thresholds, hysteresis, dwell timers, and fault timeouts."""

    detumble_exit_deg_s: float = Field(gt=0.0)
    detumble_reenter_deg_s: float = Field(gt=0.0)
    sun_acq_err_deg: float = Field(gt=0.0)
    sun_acq_rate_deg_s: float = Field(default=0.5, gt=0.0)
    dwell_s: float = Field(ge=0.0)
    max_att_cov_deg: float = Field(default=10.0, gt=0.0)
    wheel_sat_timeout_s: float = Field(default=120.0, gt=0.0)
    sensor_dropout_timeout_s: float = Field(default=60.0, gt=0.0)
    safe_reenter_dwell_s: float = Field(default=30.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_hysteresis(self) -> ModesConfig:
        if self.detumble_reenter_deg_s <= self.detumble_exit_deg_s:
            raise ValueError(
                "modes.detumble_reenter_deg_s must exceed modes.detumble_exit_deg_s."
            )
        return self


class EnvironmentConfig(_StrictModel):
    """Orbital, geomagnetic, eclipse, atmosphere, and disturbance toggles."""

    orbit_propagator: Literal["auto", "kepler_j2", "sgp4"] = "auto"
    mag_model: Literal["dipole", "igrf"] = "igrf"
    eclipse_model: Literal["none", "cylindrical", "conical"] = "conical"
    atmosphere_model: Literal["none", "exponential", "nrlmsise_lite"] = "exponential"
    f107_sfu: float = Field(default=150.0, gt=0.0)
    ap_index: float = Field(default=15.0, ge=0.0)
    enable_gravity_gradient: bool = True
    enable_aero: bool = True
    enable_srp: bool = True
    enable_residual_dipole: bool = True


class SimConfig(_StrictModel):
    """Simulation timing, seed, and epoch parameters."""

    dt_s: float = Field(gt=0.0)
    duration_orbits: float = Field(gt=0.0)
    seed: int = Field(ge=0)
    epoch_utc: datetime
    log_dt_s: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate_logging_dt(self) -> SimConfig:
        if self.log_dt_s is not None and self.log_dt_s < self.dt_s:
            raise ValueError("sim.log_dt_s must be >= sim.dt_s.")
        return self


class FeasibilityConfig(_StrictModel):
    """Pre-simulation sizing & feasibility sanity check thresholds."""

    target_slew_deg: float = Field(default=90.0, gt=0.0, le=180.0)
    max_slew_time_s: float = Field(default=180.0, gt=0.0)
    min_bw_ratio: float = Field(default=5.0, gt=1.0)
    min_torquer_margin: float = Field(default=2.0, gt=1.0)


class MonteCarloConfig(_StrictModel):
    """Monte Carlo dispersion parameters."""

    num_runs: int = Field(default=50, ge=1)
    inertia_rel_err: float = Field(default=0.10, ge=0.0, lt=0.9)
    dipole_dispersion_Am2: float = Field(default=0.005, ge=0.0)
    cg_offset_sigma_m: float = Field(default=0.005, ge=0.0)
    tumble_min_deg_s: float = Field(default=5.0, ge=0.0)
    tumble_max_deg_s: float = Field(default=20.0, ge=0.0)
    epoch_span_days: float = Field(default=180.0, ge=0.0)
    max_workers: int = Field(default=4, ge=1)

    @model_validator(mode="after")
    def _validate_tumble_bounds(self) -> MonteCarloConfig:
        if self.tumble_max_deg_s < self.tumble_min_deg_s:
            raise ValueError("montecarlo.tumble_max_deg_s must be >= tumble_min_deg_s.")
        return self


class FdirBaselinesConfig(_StrictModel):
    """Classical FDIR detector and rule-based isolator thresholds."""

    chi2_window_s: float = Field(default=30.0, gt=0.0)
    chi2_alpha_prob: float = Field(default=0.999, gt=0.0, lt=1.0)
    cusum_mean_drift_sigma: float = Field(default=0.5, gt=0.0)
    cusum_mean_threshold: float = Field(default=12.0, gt=0.0)
    cusum_var_drift_sigma: float = Field(default=0.5, gt=0.0)
    cusum_var_threshold: float = Field(default=15.0, gt=0.0)
    isolation_nis_ratio_thresh: float = Field(default=2.0, gt=0.0)
    isolation_bias_slope_deg_s2: float = Field(default=0.002, gt=0.0)


class FdirRecoveryConfig(_StrictModel):
    """Per-fault recovery policy and safety fallback parameters."""

    sun_stuck_action: Literal["gate_sun", "safe"] = "gate_sun"
    mag_fault_action: Literal["gate_mag", "safe"] = "gate_mag"
    gyro_bias_action: Literal["inflate_q_bias", "reinit_bias", "safe"] = "inflate_q_bias"
    low_conf_action: Literal["safe", "hold"] = "safe"
    gyro_q_bias_inflate_factor: float = Field(default=100.0, ge=1.0)
    bias_reinit_sigma_deg_h: float = Field(default=500.0, gt=0.0)
    recovery_verify_dwell_s: float = Field(default=20.0, ge=0.0)
    max_recovery_attempts_count: int = Field(default=3, ge=1)


class FdirDatasetConfig(_StrictModel):
    """FDIR randomized dataset generation and split parameters."""

    num_runs: int = Field(default=2400, ge=1)
    healthy_fraction: float = Field(default=0.62, ge=0.60, le=1.0)
    train_presets: list[str] = Field(default_factory=lambda: ["1U", "2U", "3U"], min_length=1)
    test_presets: list[str] = Field(default_factory=lambda: ["6U"], min_length=1)
    train_run_frac: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_run_frac: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_run_frac: float = Field(default=0.15, gt=0.0, lt=1.0)
    duration_orbits: float = Field(default=2.5, gt=0.0)
    dt_s: float = Field(default=0.2, gt=0.0)
    log_dt_s: float = Field(default=1.0, gt=0.0)
    seed: int = Field(default=2026, ge=0)
    onset_min_s: float = Field(default=300.0, ge=0.0)
    onset_margin_end_s: float = Field(default=600.0, gt=0.0)
    fault_duration_min_s: float = Field(default=120.0, gt=0.0)
    fault_duration_max_s: float = Field(default=6000.0, gt=0.0)
    gyro_bias_min_deg_s: float = Field(default=0.01, gt=0.0)
    gyro_bias_max_deg_s: float = Field(default=3.0, gt=0.0)
    mag_noise_mult_min: float = Field(default=3.0, gt=1.0)
    mag_noise_mult_max: float = Field(default=25.0, gt=1.0)

    @model_validator(mode="after")
    def _validate_dataset_cfg(self) -> FdirDatasetConfig:
        total_frac = self.train_run_frac + self.val_run_frac + self.test_run_frac
        if abs(total_frac - 1.0) > 1e-6:
            raise ValueError(
                f"fdir.dataset split fractions must sum to 1.0, got {total_frac:.6f}."
            )
        if set(self.train_presets) & set(self.test_presets):
            raise ValueError("fdir.dataset.train_presets and test_presets must be disjoint.")
        if self.log_dt_s < self.dt_s:
            raise ValueError("fdir.dataset.log_dt_s must be >= fdir.dataset.dt_s.")
        if self.fault_duration_max_s < self.fault_duration_min_s:
            raise ValueError(
                "fdir.dataset.fault_duration_max_s must be >= fault_duration_min_s."
            )
        if self.gyro_bias_max_deg_s < self.gyro_bias_min_deg_s:
            raise ValueError(
                "fdir.dataset.gyro_bias_max_deg_s must be >= gyro_bias_min_deg_s."
            )
        if self.mag_noise_mult_max < self.mag_noise_mult_min:
            raise ValueError(
                "fdir.dataset.mag_noise_mult_max must be >= mag_noise_mult_min."
            )
        return self


class FdirTrainingConfig(_StrictModel):
    """ML model training and calibration parameters."""

    model_type: Literal["iforest", "cnn1d", "gru"] = "cnn1d"
    batch_size: int = Field(default=64, ge=1)
    epochs: int = Field(default=40, ge=1)
    learning_rate: float = Field(default=1.0e-3, gt=0.0)
    weight_decay: float = Field(default=1.0e-4, ge=0.0)
    loss_type: Literal["weighted_ce", "focal"] = "focal"
    focal_gamma: float = Field(default=2.0, ge=0.0)
    temperature_init: float = Field(default=1.0, gt=0.0)
    val_patience_epochs: int = Field(default=8, ge=1)
    seed: int = Field(default=2026, ge=0)


class FdirExportConfig(_StrictModel):
    """Export, quantization, and embedded footprint targets."""

    max_model_size_kb: float = Field(default=100.0, gt=0.0)
    max_latency_ms: float = Field(default=1.0, gt=0.0)
    quantize_int8: bool = True


class FdirConfig(_StrictModel):
    """Top-level Sensor FDIR configuration section."""

    enabled: bool = False
    sample_dt_s: float = Field(default=1.0, gt=0.0)
    window_s: float = Field(default=60.0, gt=0.0)
    long_window_s: float = Field(default=5700.0, gt=0.0)
    long_window_stride_s: float = Field(default=30.0, gt=0.0)
    persistence_k: int = Field(default=4, ge=1)
    persistence_n: int = Field(default=6, ge=1)
    cooldown_s: float = Field(default=30.0, ge=0.0)
    confidence_min_prob: float = Field(default=0.70, gt=0.0, le=1.0)
    ood_score_threshold: float = Field(default=0.0)
    false_alarm_budget_per_orbit: float = Field(default=0.05, gt=0.0)
    baselines: FdirBaselinesConfig = Field(default_factory=FdirBaselinesConfig)
    recovery: FdirRecoveryConfig = Field(default_factory=FdirRecoveryConfig)
    dataset: FdirDatasetConfig = Field(default_factory=FdirDatasetConfig)
    training: FdirTrainingConfig = Field(default_factory=FdirTrainingConfig)
    export: FdirExportConfig = Field(default_factory=FdirExportConfig)

    @model_validator(mode="after")
    def _validate_fdir(self) -> FdirConfig:
        if self.persistence_k > self.persistence_n:
            raise ValueError("fdir.persistence_k must be <= fdir.persistence_n.")
        if self.long_window_s < self.window_s:
            raise ValueError("fdir.long_window_s must be >= fdir.window_s.")
        if self.long_window_stride_s < self.sample_dt_s:
            raise ValueError("fdir.long_window_stride_s must be >= fdir.sample_dt_s.")
        return self


class AdcsConfig(_StrictModel):
    """Top-level validated configuration for an ADCS simulation run."""

    spacecraft: SpacecraftConfig
    orbit: OrbitConfig
    wheels: WheelsConfig
    magnetorquers: MagnetorquersConfig
    sensors: SensorsConfig
    initial: InitialStateConfig
    estimation: EstimationConfig = Field(default_factory=EstimationConfig)
    control: ControlConfig
    modes: ModesConfig
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    sim: SimConfig
    feasibility: FeasibilityConfig = Field(default_factory=FeasibilityConfig)
    montecarlo: MonteCarloConfig = Field(default_factory=MonteCarloConfig)
    fdir: FdirConfig = Field(default_factory=FdirConfig)

    @model_validator(mode="after")
    def _validate_cross_section(self) -> AdcsConfig:
        if self.initial.wheel_momentum_Nms is not None:
            n_expected = self.wheels.num_wheels
            if len(self.initial.wheel_momentum_Nms) != n_expected:
                raise ValueError(
                    f"initial.wheel_momentum_Nms length ({len(self.initial.wheel_momentum_Nms)}) "
                    f"must match wheel count ({n_expected})."
                )
            for idx, h_val in enumerate(self.initial.wheel_momentum_Nms):
                if abs(h_val) > self.wheels.max_momentum_Nms:
                    raise ValueError(
                        f"initial.wheel_momentum_Nms[{idx}]={h_val} exceeds "
                        f"wheels.max_momentum_Nms={self.wheels.max_momentum_Nms}."
                    )

        control_dt_s = 1.0 / self.control.rate_hz
        if self.sim.dt_s > control_dt_s + _SYMMETRY_ATOL:
            raise ValueError(
                f"sim.dt_s ({self.sim.dt_s}s) must be <= control period ({control_dt_s}s)."
            )

        prop = self.environment.orbit_propagator
        if self.orbit.tle is not None and prop == "kepler_j2":
            raise ValueError("environment.orbit_propagator='kepler_j2' requires orbit.keplerian.")
        if self.orbit.keplerian is not None and prop == "sgp4":
            raise ValueError("environment.orbit_propagator='sgp4' requires orbit.tle.")
        return self


def load_config(path: str | Path) -> AdcsConfig:
    """Load and validate an ADCS simulator YAML configuration file."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at root of {cfg_path}.")
    return AdcsConfig.model_validate(raw)
