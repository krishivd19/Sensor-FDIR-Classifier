"""Structurally separated truth and estimate data types.

Rule 2 enforcement: controllers and the mode manager accept ONLY Estimate,
never TruthState, enforced statically via distinct dataclass types.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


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
