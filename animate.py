#!/usr/bin/env python3
"""3D Simulation Renderer & Live Viewer for Phases 1-5 of the ATAL RL Challenge."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import time
from typing import Optional

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from auv_env import AUVDeadBalanceEnv, VERTICAL_INDICES
from pid_baseline import SimplePIDBaseline
from train import load_policy


THRUSTER_LABELS = [
    "M1 H-FR (locked)",
    "M2 V-FR",
    "M3 V-BR",
    "M4 H-BR (locked)",
    "M5 H-BL (locked)",
    "M6 V-BL",
    "M7 V-FL",
    "M8 H-FL (locked)",
]


def _add_connector_geom(
    scene: mujoco.MjvScene,
    geom_type: int,
    width: float,
    p_from: np.ndarray,
    p_to: np.ndarray,
    rgba: list[float],
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        geom_type,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        g,
        geom_type,
        float(width),
        np.asarray(p_from, dtype=np.float64),
        np.asarray(p_to, dtype=np.float64),
    )
    scene.ngeom += 1


def _add_sphere_geom(scene: mujoco.MjvScene, pos: np.ndarray, radius: float, rgba: list[float]) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def populate_fx_geoms(
    scene: mujoco.MjvScene,
    env: AUVDeadBalanceEnv,
    thrusters: np.ndarray,
    info: dict,
    trail: deque,
) -> None:
    """Inject vertical thruster exhaust arrows and off-center rocking perturbation arrow."""
    for i in VERTICAL_INDICES:
        val = float(thrusters[i])
        if abs(val) < 0.03:
            continue
        site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, f"thruster_{i + 1}")
        pos = env.data.site_xpos[site_id].copy()
        thrust_dir = env.data.site_xmat[site_id].reshape(3, 3)[:, 2]
        jet_dir = -thrust_dir * np.sign(val)
        jet_len = 0.045 + 0.24 * min(abs(val), 1.0)
        p_start = pos + 0.032 * jet_dir
        p_end = p_start + jet_len * jet_dir
        rgba = [0.35, 0.78, 0.96, 0.78] if val >= 0.0 else [0.90, 0.52, 0.20, 0.78]
        _add_connector_geom(scene, mujoco.mjtGeom.mjGEOM_ARROW, 0.011, p_start, p_end, rgba)

    if info.get("poked", False):
        f_poke = np.asarray(info["poke_force"], dtype=np.float64)
        t_poke = np.asarray(info.get("poke_torque", np.zeros(3)), dtype=np.float64)
        f_norm = float(np.linalg.norm(f_poke))
        if f_norm > 1e-3:
            f_dir = f_poke / f_norm
            auv_pos = env.data.xpos[env.auv_body_id].copy()
            arm = np.cross(f_poke, t_poke) / max(f_norm * f_norm, 1.0)
            arm = np.clip(arm, -0.18, 0.18)
            hit_pt = auv_pos + arm
            arrow_len = 0.20 + 0.010 * f_norm
            p_to = hit_pt - 0.14 * f_dir
            p_from = p_to - arrow_len * f_dir
            _add_connector_geom(scene, mujoco.mjtGeom.mjGEOM_ARROW, 0.018, p_from, p_to, [0.88, 0.22, 0.24, 0.92])

    n = len(trail)
    for idx, pt in enumerate(trail):
        alpha = 0.08 + 0.35 * ((idx + 1) / max(n, 1))
        _add_sphere_geom(scene, pt, 0.007, [0.45, 0.78, 0.92, alpha])


def _draw_hud(
    frame_rgb: np.ndarray,
    info: dict,
    step_idx: int,
    max_steps: int,
    label: str,
    tilt_hist: deque,
    depth_err_hist: deque,
    poke_hist: deque,
) -> np.ndarray:
    """Composite a 900x720 3D scene with a clean 380x720 engineering telemetry sidebar."""
    h_scene, w_scene = frame_rgb.shape[:2]
    hud_w = 380
    canvas = np.zeros((h_scene, w_scene + hud_w, 3), dtype=np.uint8)
    canvas[:, :w_scene] = frame_rgb
    canvas[:, w_scene:] = (20, 24, 31)

    poked = bool(info.get("poked", False))
    cv2.rectangle(canvas, (16, 14), (470, 62), (18, 22, 29), -1)
    border_col = (210, 72, 72) if poked else (58, 72, 92)
    cv2.rectangle(canvas, (16, 14), (470, 62), border_col, 1)
    cv2.putText(canvas, f"ATAL AUV  |  {label}", (28, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 228, 238), 1, cv2.LINE_AA)
    if poked:
        fz = float(info["poke_force"][2])
        tmag = float(np.linalg.norm(info.get("poke_torque", np.zeros(3))))
        txt = f"DISTURBANCE  Fz={fz:+.1f} N  Tau={tmag:.1f} Nm   t={step_idx * 0.02:.1f}s"
        tcol = (232, 115, 115)
    else:
        txt = f"TARGET DEPTH -1.50 m   t={step_idx * 0.02:4.1f}s / {max_steps * 0.02:.0f}s"
        tcol = (145, 175, 205)
    cv2.putText(canvas, txt, (28, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.39, tcol, 1, cv2.LINE_AA)

    cv2.line(canvas, (w_scene, 0), (w_scene, h_scene), (42, 49, 61), 1)
    x0 = w_scene + 22
    cv2.putText(canvas, "TELEMETRY", (x0, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (215, 224, 236), 1, cv2.LINE_AA)
    cv2.line(canvas, (x0, 46), (w_scene + hud_w - 22, 46), (44, 52, 66), 1)

    err_cm = info["depth_err"] * 100.0
    roll_d, pitch_d = info["rp_deg"]
    err_col = (120, 205, 165) if abs(err_cm) < 8.0 else (225, 175, 95)

    rows = [
        (f"Depth z     : {info['depth']:+.3f} m (ref -1.50)", (205, 215, 228)),
        (f"Depth Error : {err_cm:+5.1f} cm", err_col),
        (f"Roll / Pitch: {roll_d:+4.1f} / {pitch_d:+4.1f} deg", (215, 205, 160) if info["tilt_deg"] > 8 else (180, 194, 210)),
        (f"Total Thrust: {info['total_thrust_n']:5.1f} N (4 vert)", (175, 188, 205)),
    ]
    for k, (txt, col) in enumerate(rows):
        cv2.putText(canvas, txt, (x0, 74 + k * 23), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)

    y_thr = 178
    cv2.putText(canvas, "4 ACTIVE VERTICAL THRUSTERS", (x0, y_thr), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 172, 198), 1, cv2.LINE_AA)
    thr = info["thrusters"]
    bar_cx = x0 + 215
    half_w = 105
    for i in range(8):
        yy = y_thr + 18 + i * 25
        active = i in VERTICAL_INDICES
        lbl_col = (205, 218, 232) if active else (95, 105, 120)
        cv2.putText(canvas, THRUSTER_LABELS[i], (x0, yy + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.37, lbl_col, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (bar_cx - half_w, yy), (bar_cx + half_w, yy + 13), (30, 36, 46) if active else (24, 28, 35), -1)
        cv2.line(canvas, (bar_cx, yy), (bar_cx, yy + 13), (68, 78, 94) if active else (42, 48, 58), 1)
        if active:
            val = float(np.clip(thr[i], -1.0, 1.0))
            fill_w = int(round(abs(val) * half_w))
            if val >= 0:
                cv2.rectangle(canvas, (bar_cx, yy + 2), (bar_cx + fill_w, yy + 11), (86, 178, 224), -1)
            else:
                cv2.rectangle(canvas, (bar_cx - fill_w, yy + 2), (bar_cx, yy + 11), (218, 128, 56), -1)

    def _draw_plot(y_top: int, title: str, values: deque, vmin: float, vmax: float, ref_val: Optional[float], line_col: tuple, unit: str):
        pw = hud_w - 44
        ph = 96
        cv2.putText(canvas, title, (x0, y_top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 172, 198), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y_top), (x0 + pw, y_top + ph), (26, 31, 40), -1)
        cv2.rectangle(canvas, (x0, y_top), (x0 + pw, y_top + ph), (46, 54, 68), 1)
        if ref_val is not None:
            rf = (ref_val - vmin) / max(vmax - vmin, 1e-6)
            ry = y_top + ph - 4 - int(np.clip(rf, 0.0, 1.0) * (ph - 8))
            for dx in range(4, pw - 4, 10):
                cv2.line(canvas, (x0 + dx, ry), (min(x0 + dx + 5, x0 + pw - 2), ry), (75, 110, 130), 1)
        if len(values) < 2:
            return
        n = len(values)
        max_pts = values.maxlen or 150
        for idx in range(n):
            if poke_hist[idx]:
                px = x0 + int(idx * pw / max_pts)
                cv2.line(canvas, (px, y_top + 1), (px, y_top + ph - 1), (75, 32, 38), 1)
        pts = []
        for idx, v in enumerate(values):
            px = x0 + int(idx * pw / max_pts)
            frac = (v - vmin) / max(vmax - vmin, 1e-6)
            py = y_top + ph - 4 - int(np.clip(frac, 0.0, 1.0) * (ph - 8))
            pts.append((px, py))
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, line_col, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{values[-1]:.2f}{unit}", (x0 + pw - 70, y_top + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.41, line_col, 1, cv2.LINE_AA)

    _draw_plot(430, "BODY ROCKING TILT (deg)", tilt_hist, 0.0, 35.0, 0.0, (226, 184, 84), "d")
    _draw_plot(576, "ABS DEPTH ERROR (m)", depth_err_hist, 0.0, 0.8, 0.0, (120, 205, 165), "m")

    return canvas


def default_video_path(phase: int) -> Path:
    base = Path(__file__).resolve().parent
    folder = "results_depth" if phase <= 3 else "results_balance"
    return base / folder / f"phase{phase}_rollout.mp4"


def _resolve_default_ckpt(phase_override: Optional[int]) -> Path:
    base = Path(__file__).resolve().parent
    if phase_override is not None:
        return base / "checkpoints" / f"phase{phase_override}_policy.pt"
    for p in (5, 4, 3, 2):
        cand = base / "checkpoints" / f"phase{p}_policy.pt"
        if cand.exists():
            return cand
    return base / "checkpoints" / "phase4_policy.pt"


def _build_policy(checkpoint_path: Optional[str | Path], use_pid: bool, phase_override: Optional[int], action_mode_override: Optional[str]):
    if use_pid:
        ph = phase_override or 4
        tmp = AUVDeadBalanceEnv(phase=ph, action_mode=action_mode_override)
        mode = tmp.action_mode
        tmp.close()
        return SimplePIDBaseline(action_mode=mode), ph, mode, f"Phase {ph} PID ({mode})"
    ckpt_file = Path(checkpoint_path) if checkpoint_path else _resolve_default_ckpt(phase_override)
    if not ckpt_file.exists():
        raise FileNotFoundError(
            f"No trained checkpoint found at {ckpt_file}. Run `python3 challenge_template.py` first or pass `--pid`."
        )
    policy_fn, ckpt = load_policy(ckpt_file)
    ph = int(phase_override or ckpt.get("phase", 4))
    mode = action_mode_override or ckpt.get("action_mode", "vertical_4")
    return policy_fn, ph, mode, f"Phase {ph} RL PPO ({mode})"


def render_video(
    checkpoint_path: Optional[str | Path] = None,
    use_pid: bool = False,
    phase: Optional[int] = None,
    out_path: Optional[str | Path] = None,
    gif_also: bool = False,
    steps: int = 450,
    seed: int = 7,
    action_mode: Optional[str] = None,
) -> Path:
    policy_fn, ph, mode, label = _build_policy(checkpoint_path, use_pid, phase, action_mode)
    out_path = Path(out_path) if out_path is not None else default_video_path(ph)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = AUVDeadBalanceEnv(phase=ph, action_mode=mode, max_steps=steps)
    obs, info = env.reset(seed=seed)
    if hasattr(policy_fn, "reset"):
        policy_fn.reset()

    renderer = mujoco.Renderer(env.model, height=720, width=900)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [-0.06, 0.06, -1.45]
    cam.distance = 1.85
    cam.elevation = -18.0
    cam.azimuth = 132.0

    trail: deque = deque(maxlen=35)
    tilt_hist: deque = deque(maxlen=150)
    depth_err_hist: deque = deque(maxlen=150)
    poke_hist: deque = deque(maxlen=150)

    frames = []

    demo_poke_steps = {65, 175, 290, 380} if env.perturbations else set()
    for step_idx in range(steps):
        if step_idx in demo_poke_steps:
            env.trigger_poke()
        action = policy_fn(obs)
        obs, _, term, trunc, info = env.step(action)

        cam.azimuth = 132.0 + 18.0 * np.sin(step_idx * 0.012)
        trail.append(env.data.xpos[env.auv_body_id].copy())
        tilt_hist.append(info["tilt_deg"])
        depth_err_hist.append(abs(info["depth_err"]))
        poke_hist.append(bool(info["poked"]))

        renderer.update_scene(env.data, camera=cam)
        populate_fx_geoms(renderer.scene, env, info["thrusters"], info, trail)
        rgb = renderer.render()

        if step_idx % 2 == 0:
            hud_frame = _draw_hud(rgb, info, step_idx, steps, label, tilt_hist, depth_err_hist, poke_hist)
            frames.append(hud_frame)

        if term or trunc:
            break

    renderer.close()
    env.close()

    imageio.mimsave(str(out_path), frames, fps=25, macro_block_size=8)
    print(f"Saved 3D animation video ({len(frames)} frames) -> {out_path}")

    if gif_also:
        gif_path = out_path.with_suffix(".gif")
        small = [cv2.resize(f, (640, 360)) for f in frames[::2]]
        imageio.mimsave(str(gif_path), small, fps=12.5, loop=0)
        print(f"Saved GIF -> {gif_path}")

    return out_path


def run_viewer(
    checkpoint_path: Optional[str | Path] = None,
    use_pid: bool = False,
    phase: Optional[int] = None,
    seed: int = 7,
    action_mode: Optional[str] = None,
) -> None:
    import mujoco.viewer

    policy_fn, ph, mode, label = _build_policy(checkpoint_path, use_pid, phase, action_mode)
    env = AUVDeadBalanceEnv(phase=ph, action_mode=mode, max_steps=100_000)
    obs, info = env.reset(seed=seed)
    if hasattr(policy_fn, "reset"):
        policy_fn.reset()

    trail: deque = deque(maxlen=35)
    print(f"Launching interactive 3D viewer ({label}). Close window to exit.")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [-0.06, 0.06, -1.45]
        viewer.cam.distance = 1.85
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 132.0

        while viewer.is_running():
            t_start = time.time()
            action = policy_fn(obs)
            obs, _, term, trunc, info = env.step(action)
            trail.append(env.data.xpos[env.auv_body_id].copy())

            with viewer.lock():
                viewer.user_scn.ngeom = 0
                populate_fx_geoms(viewer.user_scn, env, info["thrusters"], info, trail)
            viewer.sync()

            if term or trunc:
                obs, info = env.reset()
                if hasattr(policy_fn, "reset"):
                    policy_fn.reset()
                trail.clear()

            dt_left = env.dt - (time.time() - t_start)
            if dt_left > 0:
                time.sleep(dt_left)

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate Phases 1-5 of the ATAL RL Challenge.")
    parser.add_argument("--mode", choices=["video", "viewer"], default="video")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to trained .pt policy")
    parser.add_argument("--pid", action="store_true", help="Use classical PID baseline instead of RL")
    parser.add_argument("--phase", type=int, choices=[2, 3, 4, 5], default=None)
    parser.add_argument("--action-mode", choices=["depth_1", "vertical_4", "3dof"], default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--gif", action="store_true", help="Also export an animated GIF")
    parser.add_argument("--steps", type=int, default=450)
    args = parser.parse_args()

    if args.mode == "viewer":
        run_viewer(args.ckpt, use_pid=args.pid, phase=args.phase, action_mode=args.action_mode)
    else:
        render_video(
            args.ckpt,
            use_pid=args.pid,
            phase=args.phase,
            out_path=args.out,
            gif_also=args.gif,
            steps=args.steps,
            action_mode=args.action_mode,
        )


if __name__ == "__main__":
    main()
