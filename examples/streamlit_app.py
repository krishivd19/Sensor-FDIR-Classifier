"""Optional Streamlit interactive front end for adcs-sim.

Run with:
    streamlit run examples/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from adcs_sim.analysis.feasibility import analyze_feasibility, render_feasibility_markdown
from adcs_sim.analysis.metrics import compute_sim_metrics
from adcs_sim.analysis.plots import plot_mission_summary
from adcs_sim.analysis.viz3d import export_earth_orbit_html, plot_earth_orbit_3d
from adcs_sim.config.schema import AdcsConfig, load_config
from adcs_sim.sim import run_simulation

_PRESETS_DIR = Path(__file__).resolve().parent.parent / "adcs_sim" / "config" / "presets"


def main() -> None:
    st.set_page_config(page_title="adcs-sim CubeSat ADCS Explorer", layout="wide")
    st.title("adcs-sim — CubeSat ADCS Simulator")

    preset = st.sidebar.selectbox("Preset", ["1U", "2U", "3U", "6U"], index=2)
    base = load_config(_PRESETS_DIR / f"{preset}.yaml")
    raw: dict[str, Any] = base.model_dump()

    st.sidebar.header("Spacecraft & Initial Tumble")
    tumble_scale = st.sidebar.slider("Initial rate scale", 0.2, 2.5, 1.0, 0.1)
    max_torque_mNm = st.sidebar.slider(
        "Wheel max torque [mN·m]", 0.2, 10.0, float(base.wheels.max_torque_Nm * 1e3), 0.2
    )
    max_mom_mNms = st.sidebar.slider(
        "Wheel max momentum [mN·m·s]", 1.0, 80.0, float(base.wheels.max_momentum_Nms * 1e3), 1.0
    )
    mtq_max = st.sidebar.slider(
        "MTQ max dipole [A·m²]", 0.05, 1.0, float(base.magnetorquers.max_dipole_Am2[0]), 0.05
    )
    wn = st.sidebar.slider(
        "Pointing bandwidth wn [rad/s]", 0.05, 0.8, float(base.control.pointing.wn_rad_s), 0.05
    )
    zeta = st.sidebar.slider(
        "Pointing damping zeta", 0.3, 1.5, float(base.control.pointing.zeta), 0.05
    )
    orbits = st.sidebar.slider("Duration [orbits]", 0.5, 4.0, float(base.sim.duration_orbits), 0.5)

    raw["initial"]["omega_deg_s"] = [float(x * tumble_scale) for x in base.initial.omega_deg_s]
    raw["wheels"]["max_torque_Nm"] = max_torque_mNm * 1e-3
    raw["wheels"]["max_momentum_Nms"] = max_mom_mNms * 1e-3
    raw["magnetorquers"]["max_dipole_Am2"] = [mtq_max, mtq_max, mtq_max]
    raw["control"]["pointing"]["wn_rad_s"] = wn
    raw["control"]["pointing"]["zeta"] = zeta
    raw["sim"]["duration_orbits"] = orbits

    cfg = AdcsConfig.model_validate(raw)
    feas = analyze_feasibility(cfg)
    st.markdown(render_feasibility_markdown(feas))

    if st.button("Run Closed-Loop Simulation", type="primary"):
        with st.spinner("Simulating..."):
            res = run_simulation(cfg)
            metrics = compute_sim_metrics(cfg, res)
            out_dir = Path("results/streamlit")
            plots = plot_mission_summary(
                res.times_s,
                res.omega_true_rad_s,
                res.pointing_err_deg,
                res.est_err_deg,
                res.h_wheels_Nms,
                res.dipole_cmd_Am2,
                tuple(m.value for m in res.modes),
                res.orbit_period_s,
                cfg.wheels.max_momentum_Nms,
                out_dir,
            )
            plot_3d = plot_earth_orbit_3d(res, cfg, out_dir / "earth_orbit_3d.png")
            html_3d = export_earth_orbit_html(res, cfg, out_dir / "earth_orbit_3d.html")
        st.success(
            f"Final Mode: {metrics.final_mode.value} | "
            f"Nadir p95: {metrics.pointing_err_p95_deg:.3f}° | "
            f"Peak Wheel: {metrics.peak_wheel_frac * 100:.1f}%"
        )
        col1, col2 = st.columns(2)
        col1.image(str(plots[0]), caption="Attitude Error & Body Rates")
        col2.image(str(plots[1]), caption="Reaction Wheels & Magnetorquers")
        st.subheader("Interactive 3D Earth Orbit & Spacecraft Attitude")
        components.html(html_3d.read_text(encoding="utf-8"), height=620)
        st.image(str(plot_3d), caption="3D ECI Earth Orbit & Attitude Snapshot")


if __name__ == "__main__":
    main()
