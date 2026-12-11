"""Validation tests for adcs_sim.config.schema."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from adcs_sim.config.schema import AdcsConfig, load_config


def _base_config_dict() -> dict[str, Any]:
    return {
        "spacecraft": {
            "name": "Test3U",
            "mass_kg": 4.0,
            "inertia_kgm2": [
                [0.04, 0.0, 0.0],
                [0.0, 0.04, 0.0],
                [0.0, 0.0, 0.012],
            ],
            "cg_offset_m": [0.002, -0.001, 0.005],
            "area_m2": 0.03,
            "cd": 2.2,
            "cr": 1.3,
            "residual_dipole_Am2": [0.001, -0.001, 0.002],
        },
        "orbit": {
            "keplerian": {
                "alt_km": 500.0,
                "inc_deg": 97.4,
                "raan_deg": 45.0,
                "ecc": 0.001,
                "argp_deg": 0.0,
                "ta_deg": 0.0,
            }
        },
        "wheels": {
            "config": "pyramid4",
            "pyramid_angle_deg": 26.57,
            "max_torque_Nm": 0.002,
            "max_momentum_Nms": 0.02,
            "inertia_kgm2": 2.0e-5,
            "friction": {"coulomb_Nm": 1.0e-5, "viscous_Nms": 1.0e-6},
            "motor_tau_s": 0.02,
        },
        "magnetorquers": {
            "max_dipole_Am2": [0.2, 0.2, 0.2],
            "actuate_ms": 800.0,
            "sample_ms": 200.0,
        },
        "sensors": {
            "gyro": {
                "arw_deg_rt_h": 0.15,
                "rrw_deg_h_rt_h": 5.0,
                "bias_init_deg_h": [10.0, -10.0, 5.0],
                "quantization_deg_s": 0.001,
                "rate_hz": 20.0,
            },
            "mag": {
                "noise_uT": 0.1,
                "bias_uT": [0.5, -0.3, 0.2],
                "soft_iron": [
                    [1.0, 0.01, 0.0],
                    [0.01, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "rate_hz": 10.0,
            },
            "sun": {
                "noise_deg": 0.5,
                "fov_deg": 120.0,
                "albedo_err_deg": 1.0,
                "mounting": [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                "rate_hz": 5.0,
            },
        },
        "initial": {
            "q": [1.0, 0.0, 0.0, 0.0],
            "omega_deg_s": [10.0, -8.0, 12.0],
        },
        "control": {
            "rate_hz": 4.0,
            "detumble": {"k_bdot_Am2_s_T": None, "filter_tau_s": 2.0},
            "pointing": {"wn_rad_s": 0.3, "zeta": 0.707, "mode": "pd"},
            "dump": {"on_frac": 0.75, "off_frac": 0.25, "k_dump_1_s": 0.05},
        },
        "modes": {
            "detumble_exit_deg_s": 1.0,
            "detumble_reenter_deg_s": 3.0,
            "sun_acq_err_deg": 5.0,
            "dwell_s": 20.0,
        },
        "sim": {
            "dt_s": 0.05,
            "duration_orbits": 2.0,
            "seed": 42,
            "epoch_utc": "2026-01-01T00:00:00Z",
        },
    }


def test_valid_config_and_yaml_load(tmp_path: Path) -> None:
    raw = _base_config_dict()
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg.wheels.num_wheels == 4
    assert cfg.spacecraft.name == "Test3U"


def test_inertia_validations() -> None:
    raw = _base_config_dict()
    # Non-symmetric inertia
    bad = deepcopy(raw)
    bad["spacecraft"]["inertia_kgm2"][0][1] = 0.01
    with pytest.raises(ValidationError, match="symmetric"):
        AdcsConfig.model_validate(bad)

    # Triangle inequality violation: I1 + I2 <= I3 -> (0.01 + 0.01 <= 0.05)
    bad2 = deepcopy(raw)
    bad2["spacecraft"]["inertia_kgm2"] = [
        [0.01, 0.0, 0.0],
        [0.0, 0.01, 0.0],
        [0.0, 0.0, 0.05],
    ]
    with pytest.raises(ValidationError, match="triangle inequality"):
        AdcsConfig.model_validate(bad2)


def test_tle_validation_and_mutually_exclusive_orbit() -> None:
    raw = _base_config_dict()
    iss_l1 = "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9009"
    iss_l2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"

    # Both provided
    both = deepcopy(raw)
    both["orbit"]["tle"] = [iss_l1, iss_l2]
    with pytest.raises(ValidationError, match="exactly one"):
        AdcsConfig.model_validate(both)

    # Valid TLE only
    tle_only = deepcopy(raw)
    tle_only["orbit"] = {"tle": [iss_l1, iss_l2]}
    cfg = AdcsConfig.model_validate(tle_only)
    assert cfg.orbit.tle is not None

    # Bad checksum
    bad_tle = deepcopy(raw)
    bad_tle["orbit"] = {"tle": [iss_l1[:-1] + "0", iss_l2]}
    with pytest.raises(ValidationError, match="checksum"):
        AdcsConfig.model_validate(bad_tle)


def test_cross_field_constraints() -> None:
    raw = _base_config_dict()

    # off_frac >= on_frac
    bad_dump = deepcopy(raw)
    bad_dump["control"]["dump"]["off_frac"] = 0.8
    with pytest.raises(ValidationError, match="off_frac"):
        AdcsConfig.model_validate(bad_dump)

    # detumble_reenter <= detumble_exit
    bad_mode = deepcopy(raw)
    bad_mode["modes"]["detumble_reenter_deg_s"] = 0.5
    with pytest.raises(ValidationError, match="detumble_reenter_deg_s"):
        AdcsConfig.model_validate(bad_mode)

    # custom_axes rank < 3
    bad_wheels = deepcopy(raw)
    bad_wheels["wheels"]["config"] = "custom_axes"
    bad_wheels["wheels"]["axes"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    with pytest.raises(ValidationError, match="span R\\^3"):
        AdcsConfig.model_validate(bad_wheels)

    # wheel momentum length mismatch
    bad_init = deepcopy(raw)
    bad_init["initial"]["wheel_momentum_Nms"] = [0.0, 0.0, 0.0]
    with pytest.raises(ValidationError, match="wheel count"):
        AdcsConfig.model_validate(bad_init)
