"""Generate public GitHub README showcase assets for OpenLensGS (zero hardcoded paths, 100% parameter-exact).

Outputs under `assets/`:
  1. `hero1_lens_carousel.gif` & `.png`       — Same scene rendered across Pinhole + 4 optical presets,
                                                with every panel title matching the EXACT rendered focal_mm & f_number.
  2. `hero2_3d_vs_25d_battle.gif` & `.png`    — Background-focused foreground-occlusion test comparing
                                                fair 64-sample/96px 2.5D depth-blur vs OpenLensGS True 3D,
                                                with exact mathematical crop zoom factor & disclosed ROI rule.
  3. `hero3_focus_rack_and_zoom.gif` & `.png` — Continuous focus-pull + focal zoom on real HDR + standard `.ply`.
  4. `openlens_gs_showcase.mp4`               — 30-second 720p 30 FPS H.264 showcase reel.
  5. `github_showcase_contact_sheet.png`      — Master visual verification contact sheet dynamically pulling
                                                verified metrics from `benchmarks/results/lowend_gpu_benchmark.json`.

Usage (external / offline procedural demo):
  python scripts/generate_github_showcase.py

Usage (with local showcase `.ply` / `.pt` files):
  python scripts/generate_github_showcase.py \\
      --sponza /path/to/sponza.pt --colmap-sponza /path/to/sponza_colmap \\
      --garden /path/to/garden.ply --colmap-garden /path/to/garden_colmap \\
      --flower /path/to/flower.pt --colmap-flower /path/to/flower_colmap \\
      --coffee-ply /path/to/coffee.ply
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from studio.engine_bridge import RenderState, StudioEngineBridge
from studio.splines import OpticalKeyframe, interpolate_keyframes

ASSETS_DIR = REPO_ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def _to_u8(rgb_t) -> np.ndarray:
    if rgb_t.dtype == rgb_t.new_empty(0, dtype=rgb_t.dtype).dtype and str(rgb_t.dtype) == "torch.uint8":
        return rgb_t.detach().cpu().numpy()
    return (rgb_t.clamp(0.0, 1.0).detach().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def _draw_badge(img: np.ndarray, text: str, x: int, y: int, accent=(229, 169, 59), bg_alpha: float = 0.72, scale: float = 0.58) -> np.ndarray:
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = 2 if scale >= 0.6 else 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    pad_x, pad_y = 10, 7
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(out.shape[1], x0 + tw + 2 * pad_x + 4), min(out.shape[0], y0 + th + 2 * pad_y)
    sub = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = (sub * (1.0 - bg_alpha) + np.array([12, 14, 20], dtype=np.float32) * bg_alpha).astype(np.uint8)
    out[y0:y1, x0:min(out.shape[1], x0 + 4)] = accent
    cv2.putText(out, text, (x0 + pad_x + 4, y0 + pad_y + th - 1), font, scale, (245, 248, 252), thick, cv2.LINE_AA)
    return out


def _write_hq_gif(frames_rgb: List[np.ndarray], out_gif: Path, fps: int = 14, max_w: int = 640) -> float:
    """Encode crisp 2-pass palettegen/paletteuse GIF via bundled ffmpeg."""
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        tmp_mp4 = tdp / "src.mp4"
        w0 = frames_rgb[0].shape[1]
        scale_f = f"scale={min(w0, max_w)}:-2:flags=lanczos"
        writer = imageio.get_writer(str(tmp_mp4), fps=fps, codec="libx264", quality=None, macro_block_size=1, ffmpeg_params=["-crf", "14"])
        for fr in frames_rgb:
            writer.append_data(fr)
        writer.close()
        pal = tdp / "pal.png"
        subprocess.run([FFMPEG, "-y", "-i", str(tmp_mp4), "-vf", f"fps={fps},{scale_f},palettegen=max_colors=256:stats_mode=diff", str(pal)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([FFMPEG, "-y", "-i", str(tmp_mp4), "-i", str(pal), "-lavfi", f"fps={fps},{scale_f}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3", str(out_gif)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return round(out_gif.stat().st_size / (1024 ** 2), 2)


def _render_u8(bridge: StudioEngineBridge, st: RenderState) -> Tuple[np.ndarray, Dict]:
    rgb_t, meta = bridge.render_frame_tensor(st, refine_step=False, output_dtype="uint8")
    return rgb_t.detach().cpu().numpy(), meta


def build_hero1_lens_carousel(bridge: StudioEngineBridge, scene_id: str, W: int = 960, H: int = 540, tier: str = "cinema") -> Tuple[List[np.ndarray], List[Tuple[str, np.ndarray]]]:
    """Hero 1: Same scene across Pinhole + 4 optical presets (EVERY title matches EXACT rendered focal_mm & f_number!)."""
    bridge.load_scene_by_id(scene_id)
    z0 = bridge.default_focus_dist
    is_sponza = (scene_id == "hero_sponza")
    exp0 = 0.88 if is_sponza else bridge.default_exposure
    z_focus = (z0 * 0.42) if is_sponza else z0

    # Strict 1-to-1 match between panel label and exact (focal_mm, f_number) passed to OpenLensEngine!
    stops = [
        ("Pinhole 3DGS (50mm, Inf. DoF)", "pinhole", "canon_ef50_f18", 50.0, 16.0, (148, 163, 184)),
        ("Canon 50mm RAW-Cal (50mm f/2.5)", "openlens", "canon_50mm_f14_raw_cal", 50.0, 2.5, (245, 158, 11)),
        ("Petzval-Style Swirly (85mm f/1.8)", "openlens", "petzval_85_swirly", 85.0, 1.8, (251, 146, 60)),
        ("Trioplan-Style Bubble (100mm f/2.8)", "openlens", "trioplan_100_bubble", 100.0, 2.8, (52, 211, 153)),
        ("Cooke-Style 2x Anamorphic (50mm f/1.6)", "openlens", "cooke_anamorphic_2x", 50.0, 1.6, (56, 189, 248)),
    ]
    stills: List[Tuple[str, np.ndarray]] = []
    gif_frames: List[np.ndarray] = []
    n_hold = 12
    n_wipe = 8
    total_steps = len(stops) * (n_hold + n_wipe)
    step_i = 0

    for idx, (label, mode, lid, fl, fnum, col) in enumerate(stops):
        nxt_label, nxt_mode, nxt_lid, nxt_fl, nxt_fnum, nxt_col = stops[(idx + 1) % len(stops)]
        st_still = RenderState(
            scene_id=scene_id, width=W, height=H, yaw_deg=0.0, pitch_deg=0.0, dolly=1.0,
            lens_preset=lid, focal_mm=fl, focus_dist=z_focus, f_number=fnum,
            exposure=exp0, tonemap="aces", tier=tier,
            split_mode=("split" if mode == "pinhole" else "single"),
            split_left="pinhole", split_right="pinhole", split_pos=0.5, progressive=False,
        )
        still_u8, _ = _render_u8(bridge, st_still)
        stills.append((label, still_u8))

        for _ in range(n_hold):
            yaw = 5.0 * math.sin(2.0 * math.pi * step_i / total_steps)
            st = RenderState(
                scene_id=scene_id, width=W, height=H, yaw_deg=yaw, pitch_deg=0.0, dolly=1.0,
                lens_preset=lid, focal_mm=fl, focus_dist=z_focus, f_number=fnum,
                exposure=exp0, tonemap="aces", tier=tier,
                split_mode=("split" if mode == "pinhole" else "single"),
                split_left="pinhole", split_right="pinhole", split_pos=0.5, progressive=False,
            )
            fr, _ = _render_u8(bridge, st)
            gif_frames.append(_draw_badge(fr, label, 16, 16, accent=col))
            step_i += 1

        for w_i in range(n_wipe):
            u = (w_i + 1) / float(n_wipe + 1)
            yaw = 5.0 * math.sin(2.0 * math.pi * step_i / total_steps)
            st_a = RenderState(
                scene_id=scene_id, width=W, height=H, yaw_deg=yaw, pitch_deg=0.0, dolly=1.0,
                lens_preset=lid, focal_mm=fl, focus_dist=z_focus, f_number=fnum,
                exposure=exp0, tonemap="aces", tier=tier,
                split_mode=("split" if mode == "pinhole" else "single"),
                split_left="pinhole", split_right="pinhole", split_pos=0.5, progressive=False,
            )
            st_b = RenderState(
                scene_id=scene_id, width=W, height=H, yaw_deg=yaw, pitch_deg=0.0, dolly=1.0,
                lens_preset=nxt_lid, focal_mm=nxt_fl, focus_dist=z_focus, f_number=nxt_fnum,
                exposure=exp0, tonemap="aces", tier=tier,
                split_mode=("split" if nxt_mode == "pinhole" else "single"),
                split_left="pinhole", split_right="pinhole", split_pos=0.5, progressive=False,
            )
            fa, _ = _render_u8(bridge, st_a)
            fb, _ = _render_u8(bridge, st_b)
            cut = int(round((1.0 - u) * W))
            comp = np.concatenate([fa[:, :cut], fb[:, cut:]], axis=1)
            cv2.line(comp, (cut, 0), (cut, H - 1), (229, 169, 59), 2)
            comp = _draw_badge(comp, label, 16, 16, accent=col, scale=0.52)
            comp = _draw_badge(comp, nxt_label, max(W - 430, cut + 10), H - 44, accent=nxt_col, scale=0.52)
            gif_frames.append(comp)
            step_i += 1

    fig, axes = plt.subplots(1, 5, figsize=(20.2, 4.1), dpi=160, facecolor="#090a0d")
    for ax, (label, im) in zip(axes, stills):
        ax.imshow(im)
        ax.set_title(label, color="#f1f5f9", fontsize=9.0, fontweight="bold", pad=6)
        ax.axis("off")
    plt.subplots_adjust(left=0.008, right=0.992, top=0.88, bottom=0.02, wspace=0.04)
    fig.savefig(ASSETS_DIR / "hero1_lens_carousel.png", dpi=160, facecolor="#090a0d")
    plt.close(fig)
    sz = _write_hq_gif(gif_frames, ASSETS_DIR / "hero1_lens_carousel.gif", fps=14, max_w=640)
    print(f"[Hero 1] hero1_lens_carousel.gif ({sz} MB) + .png saved", flush=True)
    return gif_frames, stills


def build_hero2_3d_vs_25d(bridge: StudioEngineBridge, scene_id: str, W: int = 960, H: int = 540, tier: str = "cinema") -> Tuple[List[np.ndarray], Dict]:
    """Hero 2: Background-focused foreground-occlusion stress test (fair 64-sample/96px 2.5D vs OpenLensGS 3D)."""
    bridge.load_scene_by_id(scene_id)
    z0 = bridge.default_focus_dist
    exp0 = bridge.default_exposure
    focus_bg = z0 * 1.75  # Focus on background foliage/wall so foreground occluder is strongly defocused

    st_25d = RenderState(
        scene_id=scene_id, width=W, height=H, yaw_deg=0.0, pitch_deg=0.0, dolly=1.0,
        lens_preset="canon_ef50_f18", focal_mm=50.0, focus_dist=focus_bg, f_number=1.8,
        exposure=exp0, tonemap="aces", tier=tier,
        split_mode="split", split_left="depth25d", split_right="depth25d", split_pos=0.5, progressive=False,
    )
    st_3d = RenderState(
        scene_id=scene_id, width=W, height=H, yaw_deg=0.0, pitch_deg=0.0, dolly=1.0,
        lens_preset="canon_ef50_f18", focal_mm=50.0, focus_dist=focus_bg, f_number=1.8,
        exposure=exp0, tonemap="aces", tier=tier,
        split_mode="single", progressive=False,
    )
    st_pin = RenderState(
        scene_id=scene_id, width=W, height=H, yaw_deg=0.0, pitch_deg=0.0, dolly=1.0,
        lens_preset="canon_ef50_f18", focal_mm=50.0, focus_dist=focus_bg, f_number=16.0,
        exposure=exp0, tonemap="aces", tier=tier,
        split_mode="split", split_left="pinhole", split_right="pinhole", split_pos=0.5, progressive=False,
    )
    img_25d, _ = _render_u8(bridge, st_25d)
    img_3d, _ = _render_u8(bridge, st_3d)
    img_pin, _ = _render_u8(bridge, st_pin)

    # Disclosed ROI rule: select the highest mean |3D - 2.5D| crop in the upper foreground-occlusion zone (16:9!)
    diff = np.abs(img_3d.astype(np.float32) - img_25d.astype(np.float32)).mean(axis=-1)
    cw, ch = 240, 135  # exact 4.00x linear crop zoom of 960x540 (960/240 = 4.00, 540/135 = 4.00!)
    zoom_x = W / float(cw)
    y_lo, y_hi = int(H * 0.02), int(H * 0.44) - ch
    x_lo, x_hi = int(W * 0.14), int(W * 0.86) - cw
    best_s, best_xy = -1.0, (W // 2 - cw // 2, H // 2 - ch // 2)
    for yy in range(y_lo, max(y_lo + 1, y_hi), 12):
        for xx in range(x_lo, max(x_lo + 1, x_hi), 12):
            sc = float(diff[yy:yy + ch, xx:xx + cw].mean())
            if sc > best_s:
                best_s = sc
                best_xy = (xx, yy)
    rx, ry = best_xy

    gif_frames: List[np.ndarray] = []
    n_f = 48
    for i in range(n_f):
        u = 0.5 - 0.38 * math.cos(2.0 * math.pi * i / n_f)
        cut = int(round(u * W))
        comp = np.concatenate([img_25d[:, :cut], img_3d[:, cut:]], axis=1)
        cv2.line(comp, (cut, 0), (cut, H - 1), (229, 169, 59), 3)
        cv2.rectangle(comp, (rx, ry), (rx + cw, ry + ch), (56, 189, 248), 2)
        comp = _draw_badge(comp, "2.5D Depth-Blur (64-spp, 96px max)", 16, 16, accent=(248, 113, 113), scale=0.55)
        comp = _draw_badge(comp, "OpenLensGS True 3D (50mm f/1.8)", W - 360, 16, accent=(52, 211, 153), scale=0.55)
        gif_frames.append(comp)

    fig = plt.figure(figsize=(15.6, 6.5), dpi=160, facecolor="#090a0d")
    fig.suptitle(
        f"Focused on Background Foliage — Foreground Occlusion Defocus Stress Test (50mm f/1.8, Identical Focus Depth | Auto-Selected Peak |3D − 2.5D| ROI: {zoom_x:.1f}× Linear Crop)",
        color="#e2e8f0", fontsize=10.2, fontweight="bold", y=0.97,
    )
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.35, 1.0], hspace=0.16, wspace=0.05, left=0.02, right=0.98, top=0.89, bottom=0.03)
    panels = [
        ("Pinhole 3DGS (Reference Geometry)", img_pin, "#94a3b8"),
        ("2.5D Depth-Blur (64-spp, 96px Radius)", img_25d, "#f87171"),
        ("OpenLensGS True 3D Lens (Cinema 64-spp)", img_3d, "#34d399"),
    ]
    for ci, (ttl, im, col) in enumerate(panels):
        ax = fig.add_subplot(gs[0, ci])
        vis = im.copy()
        cv2.rectangle(vis, (rx, ry), (rx + cw, ry + ch), (56, 189, 248), 3)
        ax.imshow(vis)
        ax.set_title(ttl, color=col, fontsize=10.0, fontweight="bold", pad=5)
        ax.axis("off")

        axz = fig.add_subplot(gs[1, ci])
        axz.imshow(im[ry:ry + ch, rx:rx + cw])
        axz.set_title(f"{zoom_x:.1f}× Linear Crop ({cw}×{ch} px, Peak-Diff Fore-Edge ROI)", color="#38bdf8", fontsize=8.8, pad=4)
        for sp in axz.spines.values():
            sp.set_edgecolor("#38bdf8"); sp.set_linewidth(1.8)
        axz.set_xticks([]); axz.set_yticks([])

    fig.savefig(ASSETS_DIR / "hero2_3d_vs_25d_battle.png", dpi=160, facecolor="#090a0d")
    plt.close(fig)
    sz = _write_hq_gif(gif_frames, ASSETS_DIR / "hero2_3d_vs_25d_battle.gif", fps=15, max_w=720)
    print(f"[Hero 2] hero2_3d_vs_25d_battle.gif ({sz} MB) + .png saved (exact crop zoom={zoom_x:.2f}x)", flush=True)
    return gif_frames, {"pinhole": img_pin, "depth25d": img_25d, "openlens": img_3d, "roi": (rx, ry, cw, ch), "zoom_x": zoom_x}


def build_hero3_focus_rack_and_ply(bridge: StudioEngineBridge, scene_a: str, scene_b: str, W: int = 960, H: int = 540, tier: str = "cinema") -> Tuple[List[np.ndarray], List[Tuple[str, np.ndarray]]]:
    """Hero 3: Continuous focus-pull + focal zoom on Real HDR + Drop-in standard SH3 `.ply`."""
    gif_frames: List[np.ndarray] = []
    stills: List[Tuple[str, np.ndarray]] = []

    bridge.load_scene_by_id(scene_a)
    z0, exp0 = bridge.default_focus_dist, bridge.default_exposure
    lbl_a = bridge.active_scene_meta.get("name", scene_a)
    kfs_a = [
        OpticalKeyframe(t=0.0, yaw_deg=-5.0, pitch_deg=0.5, dolly=0.92, focal_mm=54.0, focus_dist=z0 * 0.72, f_number=1.8, exposure=exp0, lens_preset="canon_ef50_f18"),
        OpticalKeyframe(t=0.5, yaw_deg=0.0, pitch_deg=0.0, dolly=1.06, focal_mm=86.0, focus_dist=z0 * 1.48, f_number=1.8, exposure=exp0, lens_preset="canon_ef85_f18"),
        OpticalKeyframe(t=1.0, yaw_deg=5.0, pitch_deg=-0.5, dolly=0.94, focal_mm=56.0, focus_dist=z0 * 0.78, f_number=1.8, exposure=exp0, lens_preset="canon_ef50_f18"),
    ]
    traj_a = interpolate_keyframes(kfs_a, num_frames=32, easing="smoothstep")
    for idx, kf in enumerate(traj_a):
        st = RenderState(
            scene_id=scene_a, width=W, height=H, yaw_deg=kf.yaw_deg, pitch_deg=kf.pitch_deg, dolly=kf.dolly,
            lens_preset=kf.lens_preset, focal_mm=kf.focal_mm, focus_dist=kf.focus_dist, f_number=kf.f_number,
            exposure=kf.exposure, tonemap="aces", tier=tier, progressive=False,
        )
        fr, _ = _render_u8(bridge, st)
        if idx in (2, 16):
            stills.append((f"{lbl_a} · {kf.focal_mm:.0f}mm f/{kf.f_number:.1f}", fr))
        gif_frames.append(_draw_badge(fr, f"{lbl_a} | {kf.focal_mm:.0f}mm f/{kf.f_number:.1f} | Focus Pull", 16, 16, accent=(229, 169, 59), scale=0.55))

    bridge.load_scene_by_id(scene_b)
    z1, exp1 = bridge.default_focus_dist, bridge.default_exposure
    lbl_b = bridge.active_scene_meta.get("name", scene_b)
    kfs_b = [
        OpticalKeyframe(t=0.0, yaw_deg=-20.0, pitch_deg=6.0, dolly=1.08, focal_mm=50.0, focus_dist=z1 * 0.85, f_number=1.8, exposure=exp1, lens_preset="cooke_anamorphic_2x"),
        OpticalKeyframe(t=0.5, yaw_deg=5.0, pitch_deg=2.0, dolly=1.20, focal_mm=85.0, focus_dist=z1 * 1.12, f_number=1.8, exposure=exp1, lens_preset="petzval_85_swirly"),
        OpticalKeyframe(t=1.0, yaw_deg=25.0, pitch_deg=-3.0, dolly=1.08, focal_mm=50.0, focus_dist=z1 * 0.90, f_number=2.0, exposure=exp1, lens_preset="cooke_anamorphic_2x"),
    ]
    traj_b = interpolate_keyframes(kfs_b, num_frames=32, easing="smoothstep")
    for idx, kf in enumerate(traj_b):
        st = RenderState(
            scene_id=scene_b, width=W, height=H, yaw_deg=kf.yaw_deg, pitch_deg=kf.pitch_deg, dolly=kf.dolly,
            lens_preset=kf.lens_preset, focal_mm=kf.focal_mm, focus_dist=kf.focus_dist, f_number=kf.f_number,
            exposure=kf.exposure, tonemap="aces", tier=tier, progressive=False,
        )
        fr, _ = _render_u8(bridge, st)
        if idx in (4, 18):
            stills.append((f"{lbl_b} · {kf.focal_mm:.0f}mm f/{kf.f_number:.1f}", fr))
        gif_frames.append(_draw_badge(fr, f"{lbl_b} | {kf.focal_mm:.0f}mm f/{kf.f_number:.1f}", 16, 16, accent=(56, 189, 248), scale=0.55))

    fig, axes = plt.subplots(1, 4, figsize=(19.2, 4.3), dpi=160, facecolor="#090a0d")
    for ax, (ttl, im) in zip(axes, stills[:4]):
        ax.imshow(im)
        ax.set_title(ttl, color="#f1f5f9", fontsize=9.0, fontweight="bold", pad=6)
        ax.axis("off")
    plt.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.04)
    fig.savefig(ASSETS_DIR / "hero3_focus_rack_and_zoom.png", dpi=160, facecolor="#090a0d")
    plt.close(fig)
    sz = _write_hq_gif(gif_frames, ASSETS_DIR / "hero3_focus_rack_and_zoom.gif", fps=14, max_w=640)
    print(f"[Hero 3] hero3_focus_rack_and_zoom.gif ({sz} MB) + .png saved", flush=True)
    return gif_frames, stills


def build_flagship_mp4(bridge: StudioEngineBridge, s_h1: str, s_h2: str, s_h3a: str, s_h3b: str, W: int = 1280, H: int = 720, fps: int = 30) -> Dict:
    """Build flagship 30-second 720p 30 FPS H.264 showcase reel (`assets/openlens_gs_showcase.mp4`)."""
    out_mp4 = ASSETS_DIR / "openlens_gs_showcase.mp4"
    t0 = time.perf_counter()
    writer = imageio.get_writer(
        str(out_mp4), fps=fps, codec="libx264", quality=None,
        macro_block_size=1, ffmpeg_params=["-crf", "17", "-movflags", "+faststart"],
    )
    total_frames = 0
    try:
        # Act 1 (10s): 5 optical views with exact matching parameters
        bridge.load_scene_by_id(s_h1)
        z0 = bridge.default_focus_dist
        exp0 = 0.88 if s_h1 == "hero_sponza" else bridge.default_exposure
        zf1 = (z0 * 0.42) if s_h1 == "hero_sponza" else z0
        act1 = [
            ("Canon EF 50mm f/1.8", "canon_ef50_f18", 50.0, 1.8),
            ("Canon 50mm RAW-Cal (50mm f/2.5)", "canon_50mm_f14_raw_cal", 50.0, 2.5),
            ("Petzval-Style 85mm f/1.8", "petzval_85_swirly", 85.0, 1.8),
            ("Trioplan-Style 100mm f/2.8", "trioplan_100_bubble", 100.0, 2.8),
            ("Cooke-Style 2x Anamorphic 50mm f/1.6", "cooke_anamorphic_2x", 50.0, 1.6),
        ]
        for li, (lname, lid, fl, fnum) in enumerate(act1):
            for fi in range(fps * 2):
                u = fi / float(fps * 2)
                yaw = -7.0 + 14.0 * ((li + u) / len(act1))
                st = RenderState(
                    scene_id=s_h1, width=W, height=H, yaw_deg=yaw, pitch_deg=0.0, dolly=1.0,
                    lens_preset=lid, focal_mm=fl, focus_dist=zf1, f_number=fnum,
                    exposure=exp0, tonemap="aces", tier="cinema", progressive=False,
                )
                fr, meta = _render_u8(bridge, st)
                fr = _draw_badge(fr, f"OpenLensGS | {lname} | {meta.get('cuda_ms', 0):.1f} ms CUDA", 20, 20, accent=(229, 169, 59), scale=0.65)
                writer.append_data(fr); total_frames += 1

        # Act 2 (10s): Fair 64-spp/96px 2.5D Depth-Blur vs OpenLensGS True 3D Split-Wipe + Focus Pull
        bridge.load_scene_by_id(s_h2)
        z1, exp1 = bridge.default_focus_dist, bridge.default_exposure
        for fi in range(fps * 10):
            u = fi / float(fps * 10)
            if u < 0.55:
                s = u / 0.55
                split_pos = 0.12 + 0.76 * (0.5 - 0.5 * math.cos(2.0 * math.pi * s))
                st = RenderState(
                    scene_id=s_h2, width=W, height=H, yaw_deg=-4.0 + 8.0 * s, pitch_deg=0.0, dolly=1.0,
                    lens_preset="canon_ef50_f18", focal_mm=50.0, focus_dist=z1 * 1.75, f_number=1.8,
                    exposure=exp1, tonemap="aces", tier="cinema",
                    split_mode="split", split_left="depth25d", split_right="openlens", split_pos=split_pos, progressive=False,
                )
                fr, _ = _render_u8(bridge, st)
                cut = int(round(split_pos * W))
                cv2.line(fr, (cut, 0), (cut, H - 1), (229, 169, 59), 3)
                fr = _draw_badge(fr, "LEFT: 2.5D Depth-Blur (64-spp, 96px) | RIGHT: OpenLensGS True 3D", 20, 20, accent=(52, 211, 153), scale=0.62)
            else:
                s = (u - 0.55) / 0.45
                zf = 1.0 / ((1.0 / (z1 * 0.75)) * (1.0 - s) + (1.0 / (z1 * 1.85)) * s)
                fl = 40.0 * (85.0 / 40.0) ** s
                st = RenderState(
                    scene_id=s_h2, width=W, height=H, yaw_deg=4.0 - 8.0 * s, pitch_deg=0.0, dolly=0.96 + 0.08 * s,
                    lens_preset="canon_ef85_f18", focal_mm=fl, focus_dist=zf, f_number=1.8,
                    exposure=exp1, tonemap="aces", tier="cinema", progressive=False,
                )
                fr, _ = _render_u8(bridge, st)
                fr = _draw_badge(fr, f"Focus-Pull + Zoom | {fl:.0f}mm f/1.8 | z={zf:.2f} u", 20, 20, accent=(229, 169, 59), scale=0.64)
            writer.append_data(fr); total_frames += 1

        # Act 3 (10s): Standard SH3 .PLY & Real HDR focus pull
        for sid, lid, fnum in [(s_h3b, "cooke_anamorphic_2x", 1.6), (s_h3a, "canon_50mm_f14_raw_cal", 2.5)]:
            bridge.load_scene_by_id(sid)
            zp, ep = bridge.default_focus_dist, bridge.default_exposure
            lbl_p = bridge.active_scene_meta.get("name", sid)
            for fi in range(fps * 5):
                u = fi / float(fps * 5)
                yaw = (-18.0 + 36.0 * u) if sid == s_h3b else (-5.0 + 10.0 * u)
                zf = 1.0 / ((1.0 / (zp * 0.75)) * (1.0 - u) + (1.0 / (zp * 1.40)) * u)
                st = RenderState(
                    scene_id=sid, width=W, height=H, yaw_deg=yaw, pitch_deg=2.0 * math.sin(math.pi * u),
                    dolly=(1.08 if sid == s_h3b else 0.96),
                    lens_preset=lid, focal_mm=(60.0 if sid == s_h3b else 58.0), focus_dist=zf, f_number=fnum,
                    exposure=ep, tonemap="aces", tier="cinema", progressive=False,
                )
                fr, meta = _render_u8(bridge, st)
                fr = _draw_badge(fr, f"{lbl_p} | {lid} | {meta.get('cuda_ms', 0):.1f} ms CUDA", 20, 20, accent=(56, 189, 248), scale=0.62)
                writer.append_data(fr); total_frames += 1
    finally:
        writer.close()

    info = {
        "file": out_mp4.name, "frames": total_frames, "fps": fps,
        "duration_s": round(total_frames / float(fps), 1),
        "size_mb": round(out_mp4.stat().st_size / (1024 ** 2), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[Flagship MP4] {json.dumps(info)}", flush=True)
    return info


def _build_dynamic_bench_subtitle(bench_path: Optional[Path]) -> str:
    """Parse nested `lowend_gpu_benchmark.json` dynamically — ZERO hardcoded performance figures."""
    if not bench_path or not bench_path.exists():
        return "Multi-Tier Accelerated CUDA Optical Engine (Eco / Balanced / Cinema)"
    bd = json.loads(bench_path.read_text())
    rows = bd.get("scaling_matrix", [])
    if not rows:
        return "Multi-Tier Accelerated CUDA Optical Engine (Eco / Balanced / Cinema)"
    hw = bd.get("hardware") if isinstance(bd.get("hardware"), dict) else {}
    gpu_raw = str(hw.get("measured_gpu") or bd.get("gpu") or bd.get("device") or "CUDA GPU")
    gpu_label = gpu_raw.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip() or "CUDA GPU"
    e100 = next((r["methods"].get("eco") for r in rows if r.get("resolution") == "720p" and r.get("num_gaussians") == 100000), None)
    b100 = next((r["methods"].get("balanced") for r in rows if r.get("resolution") == "720p" and r.get("num_gaussians") == 100000), None)
    e1m = next((r["methods"].get("eco") for r in rows if r.get("resolution") == "1080p" and r.get("num_gaussians") == 1000000), None)
    c1m = next((r["methods"].get("cinema") for r in rows if r.get("resolution") == "1080p" and r.get("num_gaussians") == 1000000), None)
    parts = []
    if e100 and b100:
        parts.append(f"720p/100k {gpu_label}: {e100['fps']:.0f} FPS Eco ({e100['peak_vram_mb']:.0f} MiB) / {b100['fps']:.0f} FPS Balanced ({b100['psnr_vs_v2']:.1f} dB)")
    if e1m and c1m:
        parts.append(f"1080p/1M: {e1m['fps']:.0f} FPS Eco ({e1m['peak_vram_mb']:.0f} MiB) / {c1m['fps']:.0f} FPS Cinema ({c1m['peak_vram_mb']:.0f} MiB)")
    return " • ".join(parts) if parts else "Multi-Tier Accelerated CUDA Optical Engine (Eco / Balanced / Cinema)"


def build_master_contact_sheet(h1_stills: List[Tuple[str, np.ndarray]], h2_data: Dict, h3_stills: List[Tuple[str, np.ndarray]], bench_path: Optional[Path] = None) -> Path:
    """Assemble master high-resolution visual verification contact sheet with 100% JSON-verified banner."""
    fig = plt.figure(figsize=(19.8, 14.0), dpi=170, facecolor="#0b0c10")
    outer = gridspec.GridSpec(3, 1, height_ratios=[1.0, 1.15, 1.0], hspace=0.30, left=0.02, right=0.98, top=0.915, bottom=0.03)

    bench_note = _build_dynamic_bench_subtitle(bench_path)
    fig.suptitle("OpenLensGS — Visual Showcase & Optical Verification Contact Sheet", fontsize=14.5, fontweight="bold", color="#f8fafc", y=0.972)
    fig.text(0.5, 0.944, bench_note, ha="center", fontsize=9.6, color="#94a3b8")

    # Row 1: Hero 1 (Pinhole + 4 Optical Presets, exact matching focal/f-stop labels!)
    gs1 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0], wspace=0.04)
    fig.text(0.02, 0.896, "(1) Hero 1 — Same Scene: Pinhole + 4 Optical Presets (Exact Rendered Focal Length & f-Number Shown on Every Panel)", fontsize=10.0, fontweight="bold", color="#e5a93b")
    for i, (lbl, im) in enumerate(h1_stills[:5]):
        ax = fig.add_subplot(gs1[0, i])
        ax.imshow(im)
        ax.set_title(lbl, color="#e2e8f0", fontsize=8.4, fontweight="bold", pad=4)
        ax.axis("off")

    # Row 2: Hero 2 — Background-Focused Foreground Occlusion Test (fair 64-spp/96px 2.5D vs OpenLensGS 3D)
    rx, ry, cw, ch = h2_data["roi"]
    zx = float(h2_data["zoom_x"])
    gs2 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[1], width_ratios=[1.2, 1.2, 1.2, 0.9, 0.9], wspace=0.05)
    fig.text(0.02, 0.594, f"(2) Hero 2 — Focused on Background Foliage: Fair 64-spp/96px 2.5D Depth-Blur vs OpenLensGS True 3D ({zx:.1f}× Linear Crop of Peak-Diff Fore-Edge ROI)", fontsize=10.0, fontweight="bold", color="#34d399")
    for i, (ttl, key, col) in enumerate([
        ("Pinhole 3DGS", "pinhole", "#94a3b8"),
        ("2.5D Depth-Blur (64-spp, 96px)", "depth25d", "#f87171"),
        ("OpenLensGS True 3D (Cinema 64-spp)", "openlens", "#34d399"),
    ]):
        ax = fig.add_subplot(gs2[0, i])
        vis = h2_data[key].copy()
        cv2.rectangle(vis, (rx, ry), (rx + cw, ry + ch), (56, 189, 248), 3)
        ax.imshow(vis)
        ax.set_title(ttl, color=col, fontsize=9.0, fontweight="bold", pad=4)
        ax.axis("off")
    for zi, (ttl, key, col) in enumerate([(f"{zx:.1f}× Crop: 2.5D Depth-Blur", "depth25d", "#f87171"), (f"{zx:.1f}× Crop: OpenLensGS 3D", "openlens", "#34d399")]):
        ax = fig.add_subplot(gs2[0, 3 + zi])
        ax.imshow(h2_data[key][ry:ry + ch, rx:rx + cw])
        ax.set_title(ttl, color=col, fontsize=8.8, fontweight="bold", pad=4)
        for sp in ax.spines.values():
            sp.set_edgecolor("#38bdf8"); sp.set_linewidth(1.8)
        ax.set_xticks([]); ax.set_yticks([])

    # Row 3: Hero 3 — Focus-Pull + Focal Zoom + Standard SH3 .PLY
    gs3 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[2], wspace=0.05)
    fig.text(0.02, 0.292, "(3) Hero 3 — Continuous Focus-Pull + Focal Zoom & Standard SH3 .PLY Interoperability", fontsize=10.0, fontweight="bold", color="#38bdf8")
    for i, (ttl, im) in enumerate(h3_stills[:4]):
        ax = fig.add_subplot(gs3[0, i])
        ax.imshow(im)
        ax.set_title(ttl, color="#e2e8f0", fontsize=8.6, fontweight="bold", pad=4)
        ax.axis("off")

    out_path = ASSETS_DIR / "github_showcase_contact_sheet.png"
    fig.savefig(out_path, dpi=170, facecolor="#0b0c10")
    plt.close(fig)
    print(f"[Contact Sheet] saved -> {out_path}", flush=True)
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Generate OpenLensGS GitHub showcase assets (portable CLI)")
    ap.add_argument("--sponza", type=str, default=None, help="Optional Sponza HDR .pt/.ply path for Hero 1")
    ap.add_argument("--colmap-sponza", type=str, default=None)
    ap.add_argument("--garden", type=str, default=None, help="Optional Garden .ply path for Hero 2")
    ap.add_argument("--colmap-garden", type=str, default=None)
    ap.add_argument("--flower", type=str, default=None, help="Optional Real HDR Flower .pt path for Hero 3A")
    ap.add_argument("--colmap-flower", type=str, default=None)
    ap.add_argument("--coffee-ply", type=str, default=None, help="Optional standard SH3 .ply path for Hero 3B")
    ap.add_argument("--trust-checkpoint", action="store_true", help="Opt-in for trusted legacy .pt HDR checkpoints")
    ap.add_argument("--bench-json", type=str, default=str(REPO_ROOT / "benchmarks" / "results" / "lowend_gpu_benchmark.json"))
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    bridge = StudioEngineBridge(demo_mode=True, device_str=args.device, trust_checkpoint=args.trust_checkpoint)
    fallback_id = "synthetic_bokeh_demo"

    def reg(path, colmap, cam_idx, exp, q, lens, name, sid):
        if path and Path(path).exists():
            return bridge.register_local_scene(
                path, colmap_dir=colmap, cam_idx=cam_idx, exposure=exp,
                default_focus_q=q, default_lens=lens, display_name=name,
                scene_id=sid, enforce_allowlist=False,
            )
        return fallback_id

    s_h1 = reg(args.sponza, args.colmap_sponza, 17, 0.88, 0.65, "petzval_85_swirly", "Sponza HDR", "hero_sponza")
    s_h2 = reg(args.garden, args.colmap_garden, 32, 1.0, 0.36, "canon_50mm_f14_raw_cal", "Garden 5M .PLY", "hero_garden")
    s_h3a = reg(args.flower, args.colmap_flower, 8, 0.16, 0.30, "canon_50mm_f14_raw_cal", "Real DSLR HDR Flower", "hero_flower")
    s_h3b = reg(args.coffee_ply, None, 0, 1.0, 0.45, "cooke_anamorphic_2x", "3DGS-DR Coffee .PLY", "hero_coffee")

    _, h1_stills = build_hero1_lens_carousel(bridge, s_h1)
    _, h2_data = build_hero2_3d_vs_25d(bridge, s_h2)
    _, h3_stills = build_hero3_focus_rack_and_ply(bridge, s_h3a, s_h3b)
    mp4_info = build_flagship_mp4(bridge, s_h1, s_h2, s_h3a, s_h3b)
    bp = Path(args.bench_json) if args.bench_json else None
    build_master_contact_sheet(h1_stills, h2_data, h3_stills, bench_path=bp)
    # Zero absolute server paths stored in showcase_manifest.json!
    (ASSETS_DIR / "showcase_manifest.json").write_text(json.dumps({"mp4": mp4_info}, indent=2) + "\n")
    print("[ALL SHOWCASE ASSETS GENERATED]", flush=True)


if __name__ == "__main__":
    main()
