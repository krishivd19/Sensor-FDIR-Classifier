"""Structurally separated truth and estimate data types.

Rule 2 enforcement: controllers and the mode manager accept ONLY Estimate,
never TruthState, enforced statically via distinct dataclass types.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
UInt8Array = NDArray[np.uint8]


@dataclass(frozen=True)
class TruthState:
    """True physical state of the spacecraft plant and environment (never passed to FSW)."""

    t_s: float
    q: FloatArray  # [w, x, y, z], Inertial -> Body
    omega_rad_s: FloatArray  # Body angular rate wrt Inertial, Body frame (rad/s)
    h_wheel_Nms: FloatArray  # Total wheel angular momentum, Body frame (N*m*s)
    wheel_momenta_Nms: FloatArray | None = None  # Per-wheel scalar momenta (N*m*s)
    r_eci_m: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    v_eci_m_s: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))


@dataclass(frozen=True)
class Estimate:
    """Estimated state & sensor telemetry consumed by controllers and the mode manager."""

    t_s: float
    q_hat: FloatArray  # Estimated attitude quaternion [w, x, y, z], Inertial -> Body
    omega_hat_rad_s: FloatArray  # Bias-corrected estimated body rate (rad/s)
    bias_hat_rad_s: FloatArray  # Estimated gyro bias (rad/s)
    p_cov: FloatArray  # 6x6 attitude + bias covariance
    valid: bool
    b_meas_body_T: FloatArray | None = None
    b_dot_meas_body_T_s: FloatArray | None = None
    sun_meas_body: FloatArray | None = None
    sun_valid: bool = False
    h_wheel_meas_Nms: FloatArray | None = None
    wheel_saturated: bool = False


@dataclass(frozen=True)
class MekfUpdateHistory:
    """Exact per-update MEKF innovation stream (truth-free, variable length M)."""

    times_s: FloatArray  # (M,)
    sensor_ids: UInt8Array  # (M,) 0=mag, 1=sun
    innov: FloatArray  # (M, 3)
    s_mat: FloatArray  # (M, 3, 3)
    norm_innov: FloatArray  # (M, 3) S^{-1/2} @ innov
    nis: FloatArray  # (M,)
    dof: UInt8Array  # (M,) 3 for mag, 2 for sun
    accepted: BoolArray  # (M,)
    att_corr_rad: FloatArray  # (M,)


@dataclass(frozen=True)
class FdirTelemetry:
    """Sensor/estimator-side telemetry stream for FDIR (never contains TruthState)."""

    times_s: FloatArray  # (N,)
    mag_innov_T: FloatArray  # (N, 3)
    mag_s_mat_T2: FloatArray  # (N, 3, 3)
    mag_norm_innov: FloatArray  # (N, 3)
    mag_nis: FloatArray  # (N,)
    mag_updated: BoolArray  # (N,)
    mag_accepted: BoolArray  # (N,)
    mag_blanked: BoolArray  # (N,)
    sun_innov: FloatArray  # (N, 3)
    sun_s_mat: FloatArray  # (N, 3, 3)
    sun_norm_innov: FloatArray  # (N, 3)
    sun_nis: FloatArray  # (N,)
    sun_updated: BoolArray  # (N,)
    sun_accepted: BoolArray  # (N,)
    bias_hat_rad_s: FloatArray  # (N, 3)
    dbias_hat_dt_rad_s2: FloatArray  # (N, 3)
    cov_trace_total: FloatArray  # (N,)
    cov_trace_att_rad2: FloatArray  # (N,)
    cov_trace_bias_rad2_s2: FloatArray  # (N,)
    att_corr_mag_rad: FloatArray  # (N,)
    est_valid: BoolArray  # (N,)
    eclipse_flag: BoolArray  # (N,)
    torquer_active: BoolArray  # (N,)
    mode_ids: UInt8Array  # (N,) 0=DETUMBLE, 1=SUN_ACQUIRE, 2=NADIR_POINT, 3=SAFE
    omega_hat_norm_rad_s: FloatArray  # (N,)
    gyro_valid: BoolArray  # (N,)
    mag_valid: BoolArray  # (N,)
    sun_valid: BoolArray  # (N,)
    updates: MekfUpdateHistory | None = None
