"""CLI entrypoints for OpenLensGS (`openlens-render`)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .engine import OpenLensEngine
from .lenses.presets import list_lenses
from .types import RenderConfig


def render_main() -> None:
    parser = argparse.ArgumentParser(description="OpenLensGS: Render a single 3DGS frame through a real physical lens.")
    parser.add_argument("--ply", "--scene", dest="scene", required=True, help="Path to .ply or .pt 3DGS scene")
    parser.add_argument("--lens", default="canon_ef50_f18", choices=[m.lens_id for m in list_lenses()])
    parser.add_argument("--tier", default="balanced", choices=["eco", "balanced", "cinema"])
    parser.add_argument("--f-number", type=float, default=None, help="Continuous aperture f-number (e.g. 1.8, 2.8, 8.0)")
    parser.add_argument("--focal-mm", type=float, default=None, help="Focal length in mm (24..200)")
    parser.add_argument("--focus-depth", type=float, default=None, help="Focus distance in scene units")
    parser.add_argument("--iris-blades", type=int, default=0, choices=[0, 5, 6, 7, 9])
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--out", default="render_openlens.png")
    args = parser.parse_args()

    engine = OpenLensEngine(device="cuda")
    scene = engine.load_scene(args.scene, width=args.width, height=args.height)
    assert scene.default_camera is not None
    cfg = RenderConfig(
        lens_id=args.lens,
        tier=args.tier,
        f_number=args.f_number,
        focal_mm=args.focal_mm,
        focus_depth=args.focus_depth,
        iris_blades=args.iris_blades,
        output_dtype="uint8",
    )
    res = engine.render(scene.default_camera, cfg, profile=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(res.image.cpu().numpy()).save(out_path)
    print(
        f"Saved {out_path} ({args.width}x{args.height}, lens={args.lens}, tier={args.tier}) | "
        f"CUDA {res.stats['cuda_ms']:.2f} ms ({res.stats['fps']:.1f} FPS) | "
        f"Active VRAM {res.stats['active_vram_mb']:.0f} MB"
    )
