"""Measure OpenLensGS Darkroom Studio server-side Render + JPEG Encode latency and write raw JSON.

Timing scope:
  Measures server-side GPU render + cv2 JPEG encode (`StudioEngineBridge.render_frame_jpeg`) only.
  Does NOT include network transport or browser decode/display latency.

Usage:
  python scripts/bench_studio_latency.py --demo --out assets/studio_latency.json
  python scripts/bench_studio_latency.py --ply /path/to/scene.ply --scene-label Sponza --lens petzval_85_swirly --out assets/studio_latency.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from studio.engine_bridge import RenderState, StudioEngineBridge


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark Darkroom Studio server-side render + JPEG encode latency.")
    ap.add_argument("--ply", type=str, default=None, help="Path to a local .ply or .pt scene (omit or use --demo for built-in synthetic scene)")
    ap.add_argument("--colmap", type=str, default=None, help="Optional COLMAP camera directory")
    ap.add_argument("--cam-idx", type=int, default=0, help="Optional initial camera index")
    ap.add_argument("--scene-label", type=str, default=None, help="Public label stored in JSON (never writes local paths)")
    ap.add_argument("--demo", action="store_true", help="Run on built-in offline procedural 3DGS demo scene")
    ap.add_argument("--lens", type=str, default="petzval_85_swirly")
    ap.add_argument("--focal-mm", type=float, default=85.0)
    ap.add_argument("--f-number", type=float, default=1.8)
    ap.add_argument("--focus-scale", type=float, default=0.42)
    ap.add_argument("--exposure", type=float, default=0.88)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--trust-checkpoint", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=str, default="assets/studio_latency.json")
    args = ap.parse_args(argv)

    bridge = StudioEngineBridge(
        ply_path=args.ply,
        demo_mode=args.demo or (args.ply is None),
        device_str=args.device,
        colmap_dir=args.colmap,
        cam_idx=args.cam_idx,
        trust_checkpoint=args.trust_checkpoint,
    )
    sid = bridge.active_scene_id
    gpu = bridge.gpu_info()
    scene_label = args.scene_label or (Path(args.ply).stem if args.ply else "synthetic_bokeh_demo")

    measurements: List[Dict[str, Any]] = []
    for (w, h) in [(960, 540), (1280, 720)]:
        for tier in ("eco", "balanced", "cinema"):
            st = RenderState(
                scene_id=sid,
                width=w,
                height=h,
                lens_preset=args.lens,
                focal_mm=args.focal_mm,
                focus_dist=max(0.15, bridge.default_focus_dist * args.focus_scale),
                f_number=args.f_number,
                exposure=args.exposure,
                tier=tier,
                progressive=False,
            )
            for _ in range(args.warmup):
                bridge.render_frame_jpeg(st, refine_step=False)
            cms, ems, sms, jpg_kbs = [], [], [], []
            last_vram = 0.0
            for _ in range(args.iters):
                jpg, m = bridge.render_frame_jpeg(st, refine_step=False)
                cms.append(float(m["cuda_ms"]))
                ems.append(float(m["encode_ms"]))
                sms.append(float(m["server_ms"]))
                jpg_kbs.append(len(jpg) / 1024.0)
                last_vram = float(m["vram_mb"])
            med_cuda = round(float(np.median(cms)), 2)
            med_enc = round(float(np.median(ems)), 2)
            med_srv = round(float(np.median(sms)), 2)
            row = {
                "resolution": f"{w}x{h}",
                "width": w,
                "height": h,
                "tier": tier,
                "cuda_ms": med_cuda,
                "encode_ms": med_enc,
                "server_ms": med_srv,
                "server_fps": round(1000.0 / max(med_srv, 0.01), 1),
                "jpeg_kb": round(float(np.median(jpg_kbs)), 1),
                "active_vram_mib": round(last_vram, 1),
            }
            measurements.append(row)
            print(
                f"SRV-JPEG {w}x{h} {tier:8s} | cuda={med_cuda:5.2f}ms enc={med_enc:4.2f}ms "
                f"server={med_srv:5.2f}ms ({row['server_fps']:5.1f} SRV FPS) "
                f"jpg={row['jpeg_kb']:.0f}KB vram={row['active_vram_mib']:.0f}MiB",
                flush=True,
            )

    payload = {
        "gpu": gpu["name"],
        "gpu_total_vram_mib": gpu["total_vram_mb"],
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "scene_label": scene_label,
        "num_gaussians": int(bridge.num_gaussians),
        "lens_preset": args.lens,
        "focal_mm": float(args.focal_mm),
        "f_number": float(args.f_number),
        "timing_scope": "server_side_render_plus_jpeg_encode_only_excludes_network_and_browser_decode",
        "warmup": int(args.warmup),
        "iters": int(args.iters),
        "measurements": measurements,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
