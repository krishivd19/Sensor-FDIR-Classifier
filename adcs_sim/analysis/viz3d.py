"""3D Earth, orbital trajectory, and spacecraft attitude visualization utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from numpy.typing import NDArray

from adcs_sim.config.schema import AdcsConfig
from adcs_sim.control.mode_manager import AdcsMode
from adcs_sim.core.quaternion import quat_rotate_vec_inv
from adcs_sim.environment.orbit import OrbitalConstants
from adcs_sim.sim import SimResult

FloatArray = NDArray[np.float64]

_MODE_COLORS: dict[AdcsMode, str] = {
    AdcsMode.DETUMBLE: "#f97316",
    AdcsMode.SUN_ACQUIRE: "#facc15",
    AdcsMode.NADIR_POINT: "#22d3ee",
    AdcsMode.SAFE: "#ef4444",
}
_SPACE_BG = "#0b1020"
_GRID_COLOR = "#334155"
_TEXT_COLOR = "#e2e8f0"


def _cuboid_proportions_from_inertia(cfg: AdcsConfig) -> tuple[float, float, float]:
    """Infer normalized [Lx, Ly, Lz] cuboid side ratios from inertia tensor and mass."""
    j_diag = np.diag(np.asarray(cfg.spacecraft.inertia_kgm2, dtype=np.float64))
    ix, iy, iz = float(j_diag[0]), float(j_diag[1]), float(j_diag[2])
    m = float(cfg.spacecraft.mass_kg)
    lx2 = max(1e-6, (6.0 / m) * (iy + iz - ix))
    ly2 = max(1e-6, (6.0 / m) * (ix + iz - iy))
    lz2 = max(1e-6, (6.0 / m) * (ix + iy - iz))
    dims = np.sqrt(np.array([lx2, ly2, lz2], dtype=np.float64))
    dims = dims / float(np.max(dims))
    return (float(dims[0]), float(dims[1]), float(dims[2]))


def _front_of_earth_mask(
    pts_km: FloatArray,
    cam_dir: FloatArray,
    re_km: float,
) -> NDArray[np.bool_]:
    """Return True for 3D points not occluded behind the Earth sphere along cam_dir."""
    depth = pts_km @ cam_dir
    perp = np.linalg.norm(pts_km - np.outer(depth, cam_dir), axis=1)
    return np.asarray((depth >= 0.0) | (perp >= re_km), dtype=np.bool_)


def plot_earth_orbit_3d(
    res: SimResult,
    cfg: AdcsConfig,
    out_path: str | Path,
) -> Path:
    """Save a 3D ECI visualization of sunlit Earth, mode-colored orbit, and CubeSat triad."""
    re_km = OrbitalConstants.re_earth_m / 1000.0
    r_km = np.asarray(res.r_eci_m, dtype=np.float64) / 1000.0
    sun_u = np.asarray(res.sun_unit_eci[-1], dtype=np.float64)
    sun_u = sun_u / max(1e-12, float(np.linalg.norm(sun_u)))

    # Orient camera ~25 deg oblique to orbital angular momentum normal so full orbit ring is visible
    elev_deg = 22.0
    azim_deg = -45.0
    h_orb = np.cross(
        np.asarray(res.r_eci_m[0], dtype=np.float64),
        np.asarray(res.v_eci_m_s[0], dtype=np.float64),
    )
    h_norm = float(np.linalg.norm(h_orb))
    if h_norm > 1e-12:
        h_hat = h_orb / h_norm
        elev_deg = max(-55.0, min(55.0, math.degrees(math.asin(float(h_hat[2]))) + 22.0))
        azim_deg = math.degrees(math.atan2(float(h_hat[1]), float(h_hat[0]))) + 20.0
    el_rad = math.radians(elev_deg)
    az_rad = math.radians(azim_deg)
    cam_dir = np.array(
        [
            math.cos(el_rad) * math.cos(az_rad),
            math.cos(el_rad) * math.sin(az_rad),
            math.sin(el_rad),
        ],
        dtype=np.float64,
    )

    fig = plt.figure(figsize=(10, 8.5), facecolor=_SPACE_BG)
    ax = fig.add_subplot(111, projection="3d", facecolor=_SPACE_BG)
    ax.computed_zorder = False
    ax.view_init(elev=elev_deg, azim=azim_deg)

    # 1. Sun-lit 3D Earth sphere (day ocean blue vs night indigo)
    u = np.linspace(0.0, 2.0 * math.pi, 64)
    v = np.linspace(0.0, math.pi, 32)
    nx = np.outer(np.cos(u), np.sin(v))
    ny = np.outer(np.sin(u), np.sin(v))
    nz = np.outer(np.ones_like(u), np.cos(v))
    xe, ye, ze = re_km * nx, re_km * ny, re_km * nz

    illum = np.clip(nx * sun_u[0] + ny * sun_u[1] + nz * sun_u[2], -0.25, 1.0)
    light_factor = np.clip((illum + 0.15) / 1.15, 0.0, 1.0)
    rgba = np.zeros((nx.shape[0], nx.shape[1], 4), dtype=np.float64)
    rgba[..., 0] = 0.05 + 0.16 * light_factor
    rgba[..., 1] = 0.10 + 0.36 * light_factor
    rgba[..., 2] = 0.22 + 0.58 * light_factor
    rgba[..., 3] = 0.96
    ax.plot_surface(
        xe, ye, ze, facecolors=rgba, rstride=1, cstride=1, shade=False, antialiased=True, zorder=3
    )

    # Latitude/longitude wireframe graticule (only front hemisphere equator arc drawn at zorder=4)
    ax.plot_wireframe(
        xe * 1.003,
        ye * 1.003,
        ze * 1.003,
        rstride=4,
        cstride=4,
        color="#93c5fd",
        alpha=0.14,
        linewidth=0.5,
        zorder=4,
    )
    eq_t = np.linspace(0.0, 2.0 * math.pi, 128)
    eq_pts = np.column_stack(
        [re_km * 1.006 * np.cos(eq_t), re_km * 1.006 * np.sin(eq_t), np.zeros_like(eq_t)]
    )
    eq_front = (eq_pts @ cam_dir) >= 0.0
    eq_x = np.where(eq_front, eq_pts[:, 0], np.nan)
    eq_y = np.where(eq_front, eq_pts[:, 1], np.nan)
    eq_z = np.where(eq_front, eq_pts[:, 2], np.nan)
    ax.plot(eq_x, eq_y, eq_z, color="#bfdbfe", alpha=0.5, linewidth=1.0, zorder=4)

    # 2. Orbit trajectory colored by ADCS mode, split front/back for clean 3D sphere occlusion
    n_pts = len(res.times_s)
    front_mask = _front_of_earth_mask(r_km, cam_dir, re_km)
    start = 0
    while start < n_pts:
        curr_mode = res.modes[start]
        end = start + 1
        while end < n_pts and res.modes[end] == curr_mode:
            end += 1
        seg_end = min(n_pts, end + 1)
        seg = r_km[start:seg_end]
        seg_front = front_mask[start:seg_end]
        ax.plot(
            np.where(seg_front, np.nan, seg[:, 0]),
            np.where(seg_front, np.nan, seg[:, 1]),
            np.where(seg_front, np.nan, seg[:, 2]),
            color=_MODE_COLORS[curr_mode],
            linewidth=1.5,
            alpha=0.55,
            zorder=1,
        )
        ax.plot(
            np.where(seg_front, seg[:, 0], np.nan),
            np.where(seg_front, seg[:, 1], np.nan),
            np.where(seg_front, seg[:, 2], np.nan),
            color=_MODE_COLORS[curr_mode],
            linewidth=2.3,
            alpha=0.98,
            zorder=6,
        )
        start = end

    # Overlay eclipse points
    eclipse_mask = np.asarray(res.sunlit_frac, dtype=np.float64) < 0.5
    for is_front, z_ord, alph in ((False, 1, 0.35), (True, 7, 0.75)):
        m = eclipse_mask & (front_mask if is_front else ~front_mask)
        if np.any(m):
            ax.scatter(
                r_km[m, 0],
                r_km[m, 1],
                r_km[m, 2],
                color="#94a3b8",
                s=7,
                alpha=alph,
                depthshade=False,
                zorder=z_ord,
            )

    # 3. Attitude body triads at key epochs + nadir vector at final point
    sample_indices = sorted(
        {0, n_pts - 1} | {max(0, min(n_pts - 1, int(k * (n_pts - 1) / 4))) for k in range(1, 4)}
    )
    triad_len_km = 0.16 * re_km
    body_axes = np.eye(3, dtype=np.float64)
    axis_colors = ("#fb7185", "#4ade80", "#38bdf8")

    for idx in sample_indices:
        pos = r_km[idx]
        q_i = res.q_true[idx]
        z_ord = 8 if bool(front_mask[idx]) else 1
        for ax_i in range(3):
            dir_eci = quat_rotate_vec_inv(q_i, body_axes[ax_i]) * triad_len_km
            ax.plot(
                [pos[0], pos[0] + dir_eci[0]],
                [pos[1], pos[1] + dir_eci[1]],
                [pos[2], pos[2] + dir_eci[2]],
                color=axis_colors[ax_i],
                linewidth=2.0 if idx == n_pts - 1 else 1.4,
                alpha=0.98 if idx == n_pts - 1 else 0.85,
                zorder=z_ord,
            )

    pos_end = r_km[-1]
    z_end = 9 if bool(front_mask[-1]) else 1
    ax.scatter([pos_end[0]], [pos_end[1]], [pos_end[2]], color="#ffffff", s=45, zorder=z_end)
    nad_mid = pos_end * (re_km / max(1e-6, float(np.linalg.norm(pos_end))))
    ax.plot(
        [pos_end[0], nad_mid[0]],
        [pos_end[1], nad_mid[1]],
        [pos_end[2], nad_mid[2]],
        color="#38bdf8",
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        zorder=z_end,
    )

    # Sun direction arrow from Earth surface out past orbit
    orbit_lim = max(float(np.max(np.linalg.norm(r_km, axis=1))) * 1.15, re_km * 1.35)
    sun_tip = sun_u * (orbit_lim * 0.92)
    sun_base = sun_u * (re_km * 1.05)
    z_sun = 8 if float(np.dot(sun_u, cam_dir)) >= -0.1 else 2
    ax.plot(
        [sun_base[0], sun_tip[0]],
        [sun_base[1], sun_tip[1]],
        [sun_base[2], sun_tip[2]],
        color="#fde047",
        linewidth=2.2,
        zorder=z_sun,
    )
    ax.scatter(
        [sun_tip[0]], [sun_tip[1]], [sun_tip[2]], color="#fde047", marker="*", s=120, zorder=z_sun
    )

    # Equal aspect & clean dark axes
    ax.set_xlim(-orbit_lim, orbit_lim)
    ax.set_ylim(-orbit_lim, orbit_lim)
    ax.set_zlim(-orbit_lim, orbit_lim)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.set_xlabel("X ECI [km]", color=_TEXT_COLOR, labelpad=8)
    ax.set_ylabel("Y ECI [km]", color=_TEXT_COLOR, labelpad=8)
    ax.set_zlabel("Z ECI [km]", color=_TEXT_COLOR, labelpad=8)
    ax.tick_params(colors=_TEXT_COLOR, labelsize=8)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor(_GRID_COLOR)
    ax.grid(True, color=_GRID_COLOR, alpha=0.45)

    n_orbits = float(res.times_s[-1] / res.orbit_period_s)
    ax.set_title(
        f"{cfg.spacecraft.name} — 3D ECI Orbit & Attitude ({n_orbits:.2f} orbits, "
        f"Final: {res.modes[-1].value})",
        color=_TEXT_COLOR,
        fontsize=12,
        pad=14,
    )

    legend_handles = [
        Line2D([0], [0], color=_MODE_COLORS[m], lw=2.2, label=m.value) for m in AdcsMode
    ] + [
        Line2D([0], [0], color="#64748b", marker="o", lw=0, markersize=4, label="Eclipse Arc"),
        Line2D([0], [0], color="#fde047", marker="*", lw=1.8, markersize=8, label="Sun Vector"),
        Line2D([0], [0], color="#38bdf8", linestyle="--", lw=1.2, label="Final Nadir / +Z_B"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        facecolor="#111827",
        edgecolor=_GRID_COLOR,
        labelcolor=_TEXT_COLOR,
        fontsize=8,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=_SPACE_BG)
    plt.close(fig)
    return out


def export_earth_orbit_html(
    res: SimResult,
    cfg: AdcsConfig,
    out_path: str | Path,
    *,
    max_frames: int = 450,
) -> Path:
    """Export an offline interactive 3D Earth + CubeSat orbit/attitude HTML5 Canvas viewer."""
    n_pts = len(res.times_s)
    stride = max(1, math.ceil(n_pts / max_frames))
    idx_list = list(range(0, n_pts, stride))
    if idx_list[-1] != n_pts - 1:
        idx_list.append(n_pts - 1)
    idx = np.asarray(idx_list, dtype=np.int64)

    r_km = np.asarray(res.r_eci_m[idx], dtype=np.float64) / 1000.0
    w_deg = np.degrees(np.asarray(res.omega_true_rad_s[idx], dtype=np.float64))
    w_norm_deg = np.linalg.norm(w_deg, axis=1)

    payload: dict[str, Any] = {
        "name": cfg.spacecraft.name,
        "re_km": OrbitalConstants.re_earth_m / 1000.0,
        "orbit_period_s": float(res.orbit_period_s),
        "box_dims": list(_cuboid_proportions_from_inertia(cfg)),
        "nadir_axis_body": [float(v) for v in cfg.control.pointing.nadir_axis_body],
        "times_s": [round(float(v), 2) for v in res.times_s[idx]],
        "r_km": [[round(float(c), 2) for c in row] for row in r_km],
        "q_true": [[round(float(c), 6) for c in row] for row in res.q_true[idx]],
        "sun_u": [round(float(c), 5) for c in res.sun_unit_eci[-1]],
        "modes": [res.modes[int(i)].value for i in idx],
        "pt_err_deg": [round(float(v), 3) for v in res.pointing_err_deg[idx]],
        "w_deg_s": [round(float(v), 3) for v in w_norm_deg],
        "sunlit": [round(float(v), 3) for v in res.sunlit_frac[idx]],
    }
    data_json = json.dumps(payload, separators=(",", ":"))
    mode_colors_json = json.dumps({m.value: c for m, c in _MODE_COLORS.items()})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{cfg.spacecraft.name} — 3D Earth &amp; ADCS Attitude Viewer</title>
  <style>
    * {{ box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }}
    body {{
      margin: 0; background: #070b14; color: #e2e8f0;
      display: flex; flex-direction: column; height: 100vh; overflow: hidden;
    }}
    header {{
      display: flex; justify-content: space-between; align-items: center;
      padding: 10px 18px; background: #0f172a; border-bottom: 1px solid #1e293b;
    }}
    h1 {{ margin: 0; font-size: 16px; font-weight: 600; }}
    .sub {{ font-size: 12px; color: #94a3b8; }}
    main {{ position: relative; flex: 1; }}
    canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
    canvas:active {{ cursor: grabbing; }}
    .hud {{
      position: absolute; top: 14px; left: 14px; width: 265px;
      background: rgba(15, 23, 42, 0.86); border: 1px solid #334155;
      border-radius: 10px; padding: 12px; font-size: 13px; backdrop-filter: blur(6px);
    }}
    .hud-row {{ display: flex; justify-content: space-between; margin: 5px 0; }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 999px;
      font-weight: 700; font-size: 11px; color: #090d16;
    }}
    .legend {{
      position: absolute; top: 14px; right: 14px;
      background: rgba(15, 23, 42, 0.86); border: 1px solid #334155;
      border-radius: 10px; padding: 10px 12px; font-size: 12px;
    }}
    .leg-item {{ display: flex; align-items: center; gap: 7px; margin: 4px 0; }}
    .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
    footer {{
      display: flex; align-items: center; gap: 12px; padding: 10px 18px;
      background: #0f172a; border-top: 1px solid #1e293b;
    }}
    button, select {{
      background: #1e293b; color: #f8fafc; border: 1px solid #334155;
      padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px;
    }}
    button:hover {{ background: #334155; }}
    input[type=range] {{ flex: 1; accent-color: #38bdf8; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>{cfg.spacecraft.name} — Interactive 3D Earth Orbit &amp; Attitude</h1>
      <div class="sub">
        Drag to rotate &bull; Scroll to zoom &bull; Switch camera to inspect CubeSat attitude
      </div>
    </div>
    <div>
      <label for="camMode" style="font-size:12px;margin-right:6px;">Camera:</label>
      <select id="camMode">
        <option value="earth">Earth + Orbit</option>
        <option value="sat">Follow CubeSat (Body Attitude)</option>
      </select>
    </div>
  </header>
  <main>
    <canvas id="scene"></canvas>
    <div class="hud">
      <div class="hud-row"><span>Mode</span><span id="hudMode" class="badge">DETUMBLE</span></div>
      <div class="hud-row"><span>Time</span><span id="hudTime">0.0 s (0.00 orb)</span></div>
      <div class="hud-row"><span>Altitude</span><span id="hudAlt">0.0 km</span></div>
      <div class="hud-row"><span>Pointing Err</span><span id="hudErr">0.00 deg</span></div>
      <div class="hud-row"><span>Body Rate |w|</span><span id="hudRate">0.00 deg/s</span></div>
      <div class="hud-row"><span>Lighting</span><span id="hudSun">Sunlit</span></div>
    </div>
    <div class="legend">
      <div style="font-weight:600;margin-bottom:4px;">ADCS Modes &amp; Vectors</div>
      <div class="leg-item"><span class="dot" style="background:#f97316"></span>DETUMBLE</div>
      <div class="leg-item"><span class="dot" style="background:#facc15"></span>SUN_ACQUIRE</div>
      <div class="leg-item"><span class="dot" style="background:#22d3ee"></span>NADIR_POINT</div>
      <div class="leg-item"><span class="dot" style="background:#ef4444"></span>SAFE</div>
      <hr style="border-color:#334155;margin:6px 0;" />
      <div class="leg-item">
        <span class="dot" style="background:#fb7185"></span>+X_B &nbsp;
        <span class="dot" style="background:#4ade80"></span>+Y_B &nbsp;
        <span class="dot" style="background:#38bdf8"></span>+Z_B
      </div>
      <div class="leg-item"><span class="dot" style="background:#fde047"></span>Sun Direction</div>
    </div>
  </main>
  <footer>
    <button id="playBtn">Pause</button>
    <label style="font-size:12px;">Speed:
      <select id="speedSel">
        <option value="1">1x</option>
        <option value="3" selected>3x</option>
        <option value="8">8x</option>
        <option value="20">20x</option>
      </select>
    </label>
    <input id="scrubber" type="range" min="0" max="1" value="0" />
  </footer>
  <script>
    const D = {data_json};
    const MODE_COLORS = {mode_colors_json};
    const canvas = document.getElementById("scene");
    const ctx = canvas.getContext("2d");
    const scrubber = document.getElementById("scrubber");
    const playBtn = document.getElementById("playBtn");
    const speedSel = document.getElementById("speedSel");
    const camSel = document.getElementById("camMode");

    scrubber.max = D.times_s.length - 1;
    let frame = 0;
    let playing = true;
    let yaw = 0.65, pitch = 0.42, zoom = 1.0;
    let dragging = false, lastX = 0, lastY = 0;

    function resize() {{
      const dpr = window.devicePixelRatio || 1;
      canvas.width = canvas.clientWidth * dpr;
      canvas.height = canvas.clientHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }}
    window.addEventListener("resize", resize);
    resize();

    canvas.addEventListener("mousedown", e => {{
      dragging = true; lastX = e.clientX; lastY = e.clientY;
    }});
    window.addEventListener("mouseup", () => {{ dragging = false; }});
    window.addEventListener("mousemove", e => {{
      if (!dragging) return;
      yaw += (e.clientX - lastX) * 0.008;
      pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - lastY) * 0.008));
      lastX = e.clientX; lastY = e.clientY;
    }});
    canvas.addEventListener("wheel", e => {{
      e.preventDefault();
      zoom = Math.max(0.35, Math.min(6.0, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
    }}, {{ passive: false }});

    playBtn.onclick = () => {{
      playing = !playing;
      playBtn.textContent = playing ? "Pause" : "Play";
    }};
    scrubber.oninput = () => {{ frame = Number(scrubber.value); }};

    // Rotate ECI vector into camera view space
    function toCam(v) {{
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const x1 = cy * v[0] + sy * v[1];
      const y1 = -sy * v[0] + cy * v[1];
      const z1 = v[2];
      const y2 = cp * y1 - sp * z1;
      const z2 = sp * y1 + cp * z1;
      return [x1, y2, z2]; // x right, y depth, z up
    }}

    function project(vCam, scale, cx, cy, centerCam) {{
      const dx = vCam[0] - centerCam[0];
      const dy = vCam[1] - centerCam[1];
      const dz = vCam[2] - centerCam[2];
      return [cx + dx * scale, cy - dz * scale, dy];
    }}

    // Body -> ECI via q (scalar-first [w, x, y, z] where q rotates Inertial -> Body)
    function bodyToEci(q, vb) {{
      const [w, x, y, z] = q;
      const [vx, vy, vz] = vb;
      const tx = 2 * (y * vz - z * vy);
      const ty = 2 * (z * vx - x * vz);
      const tz = 2 * (x * vy - y * vx);
      return [
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
      ];
    }}

    function norm3(v) {{
      const n = Math.hypot(v[0], v[1], v[2]) || 1;
      return [v[0]/n, v[1]/n, v[2]/n];
    }}

    function drawArrow(p0, p1, color, width, dash=[]) {{
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(p1[0], p1[1], Math.max(2.5, width + 0.5), 0, 2*Math.PI);
      ctx.fill();
      ctx.restore();
    }}

    function drawCubeSat(posEci, q, sizeKm, scale, cx, cy, centerCam) {{
      const [bx, by, bz] = D.box_dims.map(d => d * 0.5 * sizeKm);
      const cornersB = [
        [-bx,-by,-bz],[bx,-by,-bz],[bx,by,-bz],[-bx,by,-bz],
        [-bx,-by,bz],[bx,-by,bz],[bx,by,bz],[-bx,by,bz]
      ];
      const pts = cornersB.map(c => {{
        const w = bodyToEci(q, c);
        const pw = [posEci[0] + w[0], posEci[1] + w[1], posEci[2] + w[2]];
        return project(toCam(pw), scale, cx, cy, centerCam);
      }});
      const faces = [
        {{ idx:[0,1,2,3], col:"#334155" }},
        {{ idx:[4,5,6,7], col:"#0284c7" }}, // +Z nadir/boresight face
        {{ idx:[0,1,5,4], col:"#475569" }},
        {{ idx:[2,3,7,6], col:"#475569" }},
        {{ idx:[1,2,6,5], col:"#ca8a04" }}, // +X solar wing tone
        {{ idx:[0,3,7,4], col:"#64748b" }}
      ];
      faces.sort((a,b) => {{
        const za = a.idx.reduce((s,i)=>s+pts[i][2],0)/4;
        const zb = b.idx.reduce((s,i)=>s+pts[i][2],0)/4;
        return zb - za; // back-to-front (largest cam-y depth first)
      }});
      for (const f of faces) {{
        ctx.beginPath();
        f.idx.forEach((pi, k) => {{
          if (k === 0) ctx.moveTo(pts[pi][0], pts[pi][1]);
          else ctx.lineTo(pts[pi][0], pts[pi][1]);
        }});
        ctx.closePath();
        ctx.fillStyle = f.col;
        ctx.globalAlpha = 0.92;
        ctx.fill();
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = "#f8fafc";
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }}
    }}

    function drawEarthAndGrid(scale, cx, cy, centerCam) {{
      const p0 = project(toCam([0,0,0]), scale, cx, cy, centerCam);
      const radPx = D.re_km * scale;
      if (radPx < 2) return;
      // Terminator offset gradient along projected sun vector
      const sCam = toCam(D.sun_u);
      const sx = sCam[0], sz = -sCam[2];
      const gx = p0[0] + sx * radPx * 0.45, gy = p0[1] + sz * radPx * 0.45;
      const grad = ctx.createRadialGradient(gx, gy, radPx * 0.12, p0[0], p0[1], radPx);
      grad.addColorStop(0, "#60a5fa");
      grad.addColorStop(0.55, "#1d4ed8");
      grad.addColorStop(1, "#09152e");
      ctx.beginPath();
      ctx.arc(p0[0], p0[1], radPx, 0, 2 * Math.PI);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = "#60a5fa";
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // Lat/lon wireframe
      ctx.strokeStyle = "rgba(191, 219, 254, 0.22)";
      ctx.lineWidth = 0.8;
      for (const latDeg of [-60, -30, 0, 30, 60]) {{
        const lat = latDeg * Math.PI / 180;
        const rLat = D.re_km * Math.cos(lat);
        const zLat = D.re_km * Math.sin(lat);
        ctx.beginPath();
        let started = false;
        for (let k = 0; k <= 64; k++) {{
          const lon = k * 2 * Math.PI / 64;
          const vc = toCam([rLat*Math.cos(lon), rLat*Math.sin(lon), zLat]);
          if (vc[1] <= 0.1 * D.re_km) {{
            const p = project(vc, scale, cx, cy, centerCam);
            if (!started) {{ ctx.moveTo(p[0], p[1]); started = true; }} else ctx.lineTo(p[0], p[1]);
          }} else {{ started = false; }}
        }}
        ctx.stroke();
      }}
      for (let m = 0; m < 6; m++) {{
        const lon = m * Math.PI / 6;
        ctx.beginPath();
        let started = false;
        for (let k = 0; k <= 64; k++) {{
          const lat = -Math.PI/2 + k * Math.PI / 64;
          const vx = D.re_km * Math.cos(lat) * Math.cos(lon);
          const vy = D.re_km * Math.cos(lat) * Math.sin(lon);
          const vc = toCam([vx, vy, D.re_km * Math.sin(lat)]);
          if (vc[1] <= 0.1 * D.re_km) {{
            const p = project(vc, scale, cx, cy, centerCam);
            if (!started) {{ ctx.moveTo(p[0], p[1]); started = true; }} else ctx.lineTo(p[0], p[1]);
          }} else {{ started = false; }}
        }}
        ctx.stroke();
      }}
    }}

    function render() {{
      const W = canvas.clientWidth, H = canvas.clientHeight;
      ctx.clearRect(0, 0, W, H);
      const followSat = camSel.value === "sat";
      const pos = D.r_km[frame];
      const q = D.q_true[frame];
      const maxR = D.re_km * 1.45;
      const scale = followSat
        ? (Math.min(W, H) * 0.095 * zoom)
        : (Math.min(W, H) * 0.42 * zoom / maxR);
      const centerCam = followSat ? toCam(pos) : [0, 0, 0];
      const cx = W * 0.5, cy = H * 0.5;

      // Draw Earth first if in Earth mode or far behind in Sat mode
      drawEarthAndGrid(scale, cx, cy, centerCam);

      // Orbit path colored by mode
      for (let i = 0; i < D.r_km.length - 1; i++) {{
        const pA = project(toCam(D.r_km[i]), scale, cx, cy, centerCam);
        const pB = project(toCam(D.r_km[i+1]), scale, cx, cy, centerCam);
        ctx.strokeStyle = D.sunlit[i] < 0.5 ? "#475569" : (MODE_COLORS[D.modes[i]] || "#22d3ee");
        ctx.lineWidth = i <= frame ? 2.2 : 1.0;
        ctx.globalAlpha = i <= frame ? 0.95 : 0.35;
        ctx.beginPath(); ctx.moveTo(pA[0], pA[1]); ctx.lineTo(pB[0], pB[1]); ctx.stroke();
      }}
      ctx.globalAlpha = 1.0;

      // Nadir vector & Sun vector from spacecraft
      const pSat = project(toCam(pos), scale, cx, cy, centerCam);
      const nadirDir = norm3([-pos[0], -pos[1], -pos[2]]);
      const nadirLen = followSat ? 2.6 : D.re_km * 0.25;
      const nadPt = [
        pos[0] + nadirDir[0] * nadirLen,
        pos[1] + nadirDir[1] * nadirLen,
        pos[2] + nadirDir[2] * nadirLen,
      ];
      const pNad = project(toCam(nadPt), scale, cx, cy, centerCam);
      drawArrow(pSat, pNad, "#38bdf8", 1.5, [5, 4]);

      const sunBase = followSat ? pos : [0, 0, 0];
      const sunLen = followSat ? 2.6 : D.re_km * 1.32;
      const pSun0 = project(toCam(sunBase), scale, cx, cy, centerCam);
      const sunTip = [
        sunBase[0] + D.sun_u[0] * sunLen,
        sunBase[1] + D.sun_u[1] * sunLen,
        sunBase[2] + D.sun_u[2] * sunLen,
      ];
      const pSun1 = project(toCam(sunTip), scale, cx, cy, centerCam);
      drawArrow(pSun0, pSun1, "#fde047", 2.0);

      // Draw CubeSat prism + body axes
      const boxSize = followSat ? 2.1 : (D.re_km * 0.085);
      drawCubeSat(pos, q, boxSize, scale, cx, cy, centerCam);
      const axLen = boxSize * 1.15;
      const axesCols = [[1,0,0,"#fb7185"], [0,1,0,"#4ade80"], [0,0,1,"#38bdf8"]];
      for (const [ax, ay, az, col] of axesCols) {{
        const dE = bodyToEci(q, [ax*axLen, ay*axLen, az*axLen]);
        const tip = [pos[0] + dE[0], pos[1] + dE[1], pos[2] + dE[2]];
        const pTip = project(toCam(tip), scale, cx, cy, centerCam);
        drawArrow(pSat, pTip, col, 2.0);
      }}

      // Update HUD
      const mode = D.modes[frame];
      const badge = document.getElementById("hudMode");
      badge.textContent = mode;
      badge.style.background = MODE_COLORS[mode] || "#22d3ee";
      const tSec = D.times_s[frame].toFixed(1);
      const tOrb = (D.times_s[frame] / D.orbit_period_s).toFixed(2);
      document.getElementById("hudTime").textContent = `${{tSec}} s (${{tOrb}} orb)`;
      const alt = Math.hypot(pos[0], pos[1], pos[2]) - D.re_km;
      document.getElementById("hudAlt").textContent = `${{alt.toFixed(1)}} km`;
      document.getElementById("hudErr").textContent = `${{D.pt_err_deg[frame].toFixed(2)}} deg`;
      document.getElementById("hudRate").textContent = `${{D.w_deg_s[frame].toFixed(2)}} deg/s`;
      document.getElementById("hudSun").textContent = D.sunlit[frame] >= 0.5 ? "Sunlit" : "Eclipse";
    }}

    let tickAcc = 0;
    function loop() {{
      if (playing) {{
        tickAcc += Number(speedSel.value);
        if (tickAcc >= 3) {{
          const step = Math.floor(tickAcc / 3);
          tickAcc -= step * 3;
          frame = (frame + step) % D.times_s.length;
          scrubber.value = frame;
        }}
      }}
      render();
      requestAnimationFrame(loop);
    }}
    loop();
  </script>
</body>
</html>"""

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
