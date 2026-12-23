"""Standalone CLI & Library: Keyframe Camera + Focus-Rack 30–60 FPS H.264 MP4 Exporter for OpenLensGS.

Usage:
  python scripts/export_reel.py --ply /path/to/scene.ply --keyframes reel.json --out reel.mp4 --fps 60 --res 1280x720
  python scripts/export_reel.py --demo --preset focus_rack --out demo_rack.mp4 --fps 60
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import imageio.v2 as imageio
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from studio.engine_bridge import RenderState, StudioEngineBridge
from studio.splines import OpticalKeyframe, interpolate_keyframes


def make_builtin_keyframes(preset: str, base_focus: float, base_exp: float, lens_id: str) -> List[OpticalKeyframe]:
    """Built-in cinema camera + focus-rack trajectories for 1-command CLI reel generation."""
    if preset == "focus_rack":
        return [
            OpticalKeyframe(t=0.0, yaw_deg=-8.0, pitch_deg=1.5, dolly=1.0, focal_mm=50.0, focus_dist=max(0.25, base_focus * 0.65), f_number=1.8, exposure=base_exp, lens_preset=lens_id),
            OpticalKeyframe(t=0.35, yaw_deg=0.0, pitch_deg=0.0, dolly=0.96, focal_mm=55.0, focus_dist=base_focus, f_number=1.6, exposure=base_exp, lens_preset=lens_id),
            OpticalKeyframe(t=0.70, yaw_deg=8.0, pitch_deg=-1.5, dolly=1.02, focal_mm=75.0, focus_dist=base_focus * 2.1, f_number=1.8, exposure=base_exp, lens_preset=lens_id),
            OpticalKeyframe(t=1.0, yaw_deg=12.0, pitch_deg=0.0, dolly=1.05, focal_mm=50.0, focus_dist=base_focus * 0.85, f_number=1.8, exposure=base_exp, lens_preset=lens_id),
        ]
    if preset == "dolly_zoom":
        return [
            OpticalKeyframe(t=0.0, yaw_deg=-6.0, pitch_deg=0.0, dolly=0.78, focal_mm=35.0, focus_dist=base_focus, f_number=1.8, exposure=base_exp, lens_preset=lens_id),
            OpticalKeyframe(t=0.5, yaw_deg=0.0, pitch_deg=1.0, dolly=1.18, focal_mm=85.0, focus_dist=base_focus * 1.15, f_number=1.8, exposure=base_exp, lens_preset=lens_id),
            OpticalKeyframe(t=1.0, yaw_deg=6.0, pitch_deg=0.0, dolly=0.82, focal_mm=40.0, focus_dist=base_focus, f_number=1.8, exposure=base_exp, lens_preset=lens_id),
        ]
    if preset == "split_wipe":
        return [
            OpticalKeyframe(t=0.0, yaw_deg=-7.0, pitch_deg=0.5, dolly=1.0, focal_mm=50.0, focus_dist=base_focus, f_number=1.6, exposure=base_exp, lens_preset=lens_id, split_mode="split", split_left="depth25d", split_right="openlens", split_pos=0.12),
            OpticalKeyframe(t=0.5, yaw_deg=0.0, pitch_deg=0.0, dolly=0.98, focal_mm=50.0, focus_dist=base_focus, f_number=1.6, exposure=base_exp, lens_preset=lens_id, split_mode="split", split_left="depth25d", split_right="openlens", split_pos=0.88),
            OpticalKeyframe(t=1.0, yaw_deg=7.0, pitch_deg=-0.5, dolly=1.0, focal_mm=50.0, focus_dist=base_focus, f_number=1.6, exposure=base_exp, lens_preset=lens_id, split_mode="split", split_left="depth25d", split_right="openlens", split_pos=0.12),
        ]
    if preset == "lens_carousel":
        return [
            OpticalKeyframe(t=0.00, yaw_deg=-7.0, pitch_deg=0.5, dolly=1.00, focal_mm=50.0, focus_dist=base_focus, f_number=1.8, exposure=base_exp, lens_preset="canon_ef50_f18"),
            OpticalKeyframe(t=0.33, yaw_deg=-2.0, pitch_deg=0.0, dolly=0.98, focal_mm=85.0, focus_dist=base_focus, f_number=1.8, exposure=base_exp, lens_preset="petzval_85_swirly"),
            OpticalKeyframe(t=0.66, yaw_deg=3.0, pitch_deg=-0.5, dolly=1.00, focal_mm=100.0, focus_dist=base_focus, f_number=2.8, exposure=base_exp, lens_preset="trioplan_100_bubble"),
            OpticalKeyframe(t=1.00, yaw_deg=7.0, pitch_deg=0.0, dolly=1.02, focal_mm=50.0, focus_dist=base_focus, f_number=1.8, exposure=base_exp, lens_preset="cooke_anamorphic_2x"),
        ]
    raise ValueError(f"Unknown built-in preset: {preset}")


def export_mp4_reel(
    bridge: StudioEngineBridge,
    keyframes: List[OpticalKeyframe],
    out_path: Path,
    width: int = 1280,
    height: int = 720,
    fps: int = 60,
    duration_s: float = 5.0,
    tier: str = "cinema",
    tonemap: str = "aces",
    easing: str = "smoothstep",
    loop: bool = False,
    crf: int = 17,
) -> Dict[str, object]:
    """Render keyframe trajectory and write high-bitrate H.264 MP4."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = max(2, int(round(fps * duration_s)))
    traj = interpolate_keyframes(keyframes, num_frames=num_frames, easing=easing, loop=loop)
    snap = bridge.get_scene_snapshot(bridge.active_scene_id)
    t0 = time.perf_counter()
    cuda_ms_list: List[float] = []

    writer = imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        quality=None,
        macro_block_size=1,
        ffmpeg_params=["-crf", str(crf), "-movflags", "+faststart"],
    )
    try:
        for i, kf in enumerate(traj):
            st = RenderState(
                scene_id=snap.scene_id,
                width=width,
                height=height,
                yaw_deg=kf.yaw_deg,
                pitch_deg=kf.pitch_deg,
                dolly=kf.dolly,
                pan_x=kf.pan_x,
                pan_y=kf.pan_y,
                lens_preset=kf.lens_preset,
                focal_mm=kf.focal_mm,
                focus_dist=kf.focus_dist,
                f_number=kf.f_number,
                iris_blades=kf.iris_blades,
                exposure=kf.exposure,
                tonemap=tonemap,
                tier=tier,
                split_mode=kf.split_mode,
                split_left=kf.split_left,
                split_right=kf.split_right,
                split_pos=kf.split_pos,
                progressive=False,
                reset_progressive=True,
            )
            rgb_u8, meta = bridge.render_frame_tensor(st, refine_step=False, output_dtype="uint8", snapshot=snap)
            cuda_ms_list.append(float(meta.get("cuda_ms", 0.0)))
            writer.append_data(rgb_u8.detach().cpu().numpy())
            if (i + 1) % max(1, fps) == 0 or i == num_frames - 1:
                print(f"  [export_reel] {i+1:4d}/{num_frames} frames ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        writer.close()

    elapsed = time.perf_counter() - t0
    return {
        "out_path": out_path.name,
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": num_frames,
        "duration_s": round(num_frames / float(fps), 2),
        "tier": tier,
        "elapsed_s": round(elapsed, 2),
        "mean_cuda_ms": round(float(np.mean(cuda_ms_list)), 2) if cuda_ms_list else 0.0,
        "size_mb": round(out_path.stat().st_size / (1024 ** 2), 2),
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="OpenLensGS 30–60 FPS Keyframe Cinema MP4 Exporter")
    ap.add_argument("--ply", type=str, default=None, help="Path to a local .ply or .pt scene")
    ap.add_argument("--colmap", type=str, default=None, help="Optional COLMAP camera directory")
    ap.add_argument("--demo", action="store_true", help="Use built-in offline procedural 3DGS demo scene")
    ap.add_argument("--scene", type=str, default=None, help="Registered demo scene ID")
    ap.add_argument("--keyframes", type=str, default=None, help="JSON file with list of OpticalKeyframe dicts")
    ap.add_argument("--preset", type=str, default="focus_rack", choices=["focus_rack", "dolly_zoom", "split_wipe", "lens_carousel"])
    ap.add_argument("--lens", type=str, default=None, help="Override lens preset ID")
    ap.add_argument("--out", type=str, required=True, help="Output .mp4 path")
    ap.add_argument("--res", type=str, default="1280x720", help="Resolution WxH (default 1280x720)")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--tier", type=str, default="cinema", choices=["eco", "balanced", "cinema"])
    ap.add_argument("--tonemap", type=str, default="aces", choices=["aces", "reinhard", "linear"])
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--trust-checkpoint", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args(argv)

    w, h = [int(x) for x in args.res.lower().split("x")]
    bridge = StudioEngineBridge(
        ply_path=args.ply,
        demo_mode=args.demo or (args.ply is None),
        device_str=args.device,
        colmap_dir=args.colmap,
        trust_checkpoint=args.trust_checkpoint,
    )
    if args.scene and args.ply is None:
        bridge.load_scene_by_id(args.scene)

    if args.keyframes:
        raw = json.loads(Path(args.keyframes).read_text())
        kfs = [OpticalKeyframe.from_dict(k) for k in (raw["keyframes"] if isinstance(raw, dict) else raw)]
    else:
        lens_id = args.lens or bridge.active_scene_meta.get("default_lens", "canon_ef50_f18")
        kfs = make_builtin_keyframes(args.preset, bridge.default_focus_dist, bridge.default_exposure, lens_id)

    info = export_mp4_reel(
        bridge, kfs, Path(args.out), width=w, height=h, fps=args.fps,
        duration_s=args.duration, tier=args.tier, tonemap=args.tonemap, loop=args.loop,
    )
    print(f"[DONE] {json.dumps(info)}", flush=True)


if __name__ == "__main__":
    main()
