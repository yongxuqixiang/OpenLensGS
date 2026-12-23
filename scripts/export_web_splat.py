"""Export standard 3DGS `.ply` scenes to compact 32-byte `.splat` binaries for the WebGL2 browser demo.

Format (standard antimatter15 32-byte `.splat`):
  - float32[3] position (x, y, z)
  - float32[3] linear scale (sx, sy, sz)
  - uint8[4]   rgba (sRGB/linear clamped 0..255, alpha = opacity_lin * 255)
  - uint8[4]   quat (w, x, y, z mapped via clamp(round(q * 128 + 128), 0, 255))

No machine-local absolute paths are written into the output `manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from plyfile import PlyData

from openlens_gs.io.scene_loader import (
    _C0,
    estimate_auto_camera_and_scale,
    read_colmap_cameras,
)


def load_ply_arrays(ply_path: Path) -> Dict[str, Any]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    props = {p.name for p in v.properties}

    xyz = np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], axis=1).astype(np.float32)

    if "opacity" in props:
        op_raw = np.asarray(v["opacity"], dtype=np.float32)
        op_lin = 1.0 / (1.0 + np.exp(-np.clip(op_raw, -30.0, 30.0)))
    else:
        op_lin = np.full((xyz.shape[0],), 0.9, dtype=np.float32)

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(props):
        f_dc = np.stack([np.asarray(v["f_dc_0"]), np.asarray(v["f_dc_1"]), np.asarray(v["f_dc_2"])], axis=1).astype(np.float32)
        rgb = np.clip(f_dc * _C0 + 0.5, 0.0, 1.0)
    elif {"red", "green", "blue"}.issubset(props):
        rgb = np.stack([np.asarray(v["red"]), np.asarray(v["green"]), np.asarray(v["blue"])], axis=1).astype(np.float32)
        if rgb.max() > 1.5:
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0.0, 1.0)
    else:
        rgb = np.full_like(xyz, 0.5)

    scale_names = sorted([p.name for p in v.properties if p.name.startswith("scale_")], key=lambda s: int(s.split("_")[-1]))
    if len(scale_names) >= 3:
        s_raw = np.stack([np.asarray(v[nm], dtype=np.float32) for nm in scale_names[:3]], axis=1)
        scales = np.exp(np.clip(s_raw, -16.0, 6.0)).astype(np.float32)
    else:
        scales = np.full_like(xyz, 0.02)

    rot_names = sorted([p.name for p in v.properties if p.name.startswith("rot_")], key=lambda s: int(s.split("_")[-1]))
    if len(rot_names) >= 4:
        quats = np.stack([np.asarray(v[nm], dtype=np.float32) for nm in rot_names[:4]], axis=1)
        qn = np.linalg.norm(quats, axis=1, keepdims=True)
        bad = qn[:, 0] < 1e-8
        if np.any(bad):
            quats[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            qn[bad] = 1.0
        quats = (quats / qn).astype(np.float32)
    else:
        quats = np.zeros((xyz.shape[0], 4), dtype=np.float32)
        quats[:, 0] = 1.0

    finite = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quats).all(axis=1)
        & np.isfinite(op_lin)
        & np.isfinite(rgb).all(axis=1)
        & (op_lin > 0.02)
    )
    return {
        "xyz": xyz[finite],
        "scales": scales[finite],
        "quats": quats[finite],
        "op_lin": op_lin[finite],
        "rgb": rgb[finite],
    }


def export_one_scene(
    *,
    scene_id: str,
    title: str,
    subtitle: str,
    ply_path: Path,
    colmap_dir: Optional[Path],
    out_path: Path,
    max_splats: int = 120000,
    cam_index: int = 0,
    focus_quantile: float = 35.0,
    default_lens: str = "canon_ef50_f18",
    default_f_number: float = 1.8,
    focal_mm: float = 42.0,
) -> Dict[str, Any]:
    print(f"[export] Loading {scene_id} from {ply_path.name} ...")
    arr = load_ply_arrays(ply_path)
    xyz = arr["xyz"]
    scales = arr["scales"]
    quats = arr["quats"]
    op_lin = arr["op_lin"]
    rgb = arr["rgb"]
    n_orig = int(xyz.shape[0])

    cams = read_colmap_cameras(colmap_dir) if (colmap_dir and colmap_dir.exists()) else []
    if cams:
        idx = max(0, min(len(cams) - 1, cam_index))
        cams_sel = [cams[idx]] + [c for i, c in enumerate(cams) if i != idx]
    else:
        cams_sel = None

    def_cam, center, orbit_rad, up_axis, focus_d, auto_s2mm, q15, q85 = estimate_auto_camera_and_scale(
        xyz, op_lin, discovered_cams=cams_sel, width=960, height=540, focal_mm=focal_mm
    )

    # Recompute hero focus depth & depth range cleanly relative to default camera
    R = def_cam.world_to_cam[:3, :3]
    t = def_cam.world_to_cam[:3, 3]
    cam_pos = def_cam.position.astype(np.float32)
    stride = max(1, n_orig // 60000)
    pts_sub = xyz[::stride]
    ops_sub = op_lin[::stride]
    c_sub = pts_sub @ R.T + t[None, :]
    z_sub = c_sub[:, 2]
    in_front = (z_sub > 0.1) & (ops_sub > 0.25)
    if int(in_front.sum()) >= 64:
        uv_x = def_cam.fx * (c_sub[in_front, 0] / z_sub[in_front]) + def_cam.cx
        uv_y = def_cam.fy * (c_sub[in_front, 1] / z_sub[in_front]) + def_cam.cy
        in_ctr = (uv_x > 0.25 * 960) & (uv_x < 0.75 * 960) & (uv_y > 0.25 * 540) & (uv_y < 0.75 * 540)
        z_sel = z_sub[in_front][in_ctr] if int(in_ctr.sum()) >= 32 else z_sub[in_front]
        focus_d = float(np.percentile(z_sel, focus_quantile))
        z_min = float(max(0.2, np.percentile(z_sub[in_front], 4.0)))
        z_max = float(max(focus_d * 2.2, np.percentile(z_sub[in_front], 92.0)))
    else:
        z_min = max(0.2, focus_d * 0.25)
        z_max = focus_d * 3.0

    # Derive natural hero focal length from COLMAP camera if available
    if cams_sel:
        eff_focal_mm = float(np.clip(def_cam.fx * 36.0 / float(def_cam.width), 28.0, 75.0))
    else:
        eff_focal_mm = float(focal_mm)

    # Smart hero-focused importance pruning:
    # Filter extreme needle/giant artifacts while preserving foreground + subject + crisp background context.
    dist_center = np.linalg.norm(xyz - center[None, :], axis=1)
    geom_s = np.cbrt(np.maximum(scales[:, 0] * scales[:, 1] * scales[:, 2], 1e-18))
    s_cap = float(np.percentile(geom_s, 99.6))
    keep_valid = (geom_s <= s_cap * 1.5) & (dist_center <= max(orbit_rad * 8.0, 12.0))
    v_idx = np.nonzero(keep_valid)[0]

    # Importance score balances screen coverage (opacity * linear scale^0.65) with central hero boost
    hero_weight = 1.0 / (1.0 + (dist_center[v_idx] / max(orbit_rad * 1.4, 0.5)) ** 2)
    # Mix hero detail (80%) and broader surrounding context (20%)
    score = op_lin[v_idx] * np.power(np.maximum(geom_s[v_idx], 1e-6), 0.55) * (0.20 + 0.80 * hero_weight)

    n_keep = min(int(max_splats), int(v_idx.shape[0]))
    if n_keep < v_idx.shape[0]:
        # Deterministic top-k selection by importance score
        top_local = np.argpartition(score, -n_keep)[-n_keep:]
        sel = v_idx[top_local]
        sel_score = score[top_local]
        order = np.argsort(-sel_score)
        sel = sel[order]
    else:
        order = np.argsort(-score)
        sel = v_idx[order]

    xyz_k = xyz[sel]
    sc_k = scales[sel].copy()
    q_k = quats[sel]
    op_k = op_lin[sel]
    rgb_k = rgb[sel]

    # Gentle density compensation so pruned 120k scenes stay solid without big holes
    if n_orig > n_keep:
        density_boost = float(np.clip((n_orig / float(n_keep)) ** 0.14, 1.0, 1.55))
        sc_k *= density_boost

    # Pack standard 32-byte .splat buffer
    dtype = np.dtype([
        ("pos", "<f4", 3),
        ("scale", "<f4", 3),
        ("rgba", "u1", 4),
        ("quat", "u1", 4),
    ])
    buf = np.empty(n_keep, dtype=dtype)
    buf["pos"] = xyz_k
    buf["scale"] = sc_k
    rgba = np.empty((n_keep, 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(rgb_k * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = np.clip(np.round(op_k * 255.0), 0, 255).astype(np.uint8)
    buf["rgba"] = rgba
    buf["quat"] = np.clip(np.round(q_k * 128.0 + 128.0), 0, 255).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf.tobytes())
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[export] Wrote {out_path.name}: {n_keep:,} / {n_orig:,} splats ({size_mb:.2f} MB), focus={focus_d:.2f}, focal={eff_focal_mm:.1f}mm")

    # Compute exact OpenCV look_at vectors from def_cam
    c2w = def_cam.cam_to_world
    forward = c2w[:3, 2].astype(np.float64)
    forward = forward / max(np.linalg.norm(forward), 1e-8)
    up_cam = (-c2w[:3, 1]).astype(np.float64)
    up_cam = up_cam / max(np.linalg.norm(up_cam), 1e-8)
    target = cam_pos.astype(np.float64) + forward * max(orbit_rad, 0.2)

    # Set orbit target to weighted scene center projected onto forward ray so orbiting pivots cleanly around the subject
    t_proj = float(np.dot(center.astype(np.float64) - cam_pos.astype(np.float64), forward))
    if t_proj > 0.2:
        target = cam_pos.astype(np.float64) + forward * t_proj
        eff_radius = t_proj
    else:
        eff_radius = float(orbit_rad)

    scene_to_mm = float(np.clip(2000.0 / max(focus_d, 0.1), 50.0, 5000.0))

    return {
        "id": scene_id,
        "title": title,
        "subtitle": subtitle,
        "file": out_path.name,
        "num_splats": n_keep,
        "source_splats": n_orig,
        "size_mb": round(size_mb, 2),
        "is_linear_hdr": False,
        "default_lens": default_lens,
        "default_f_number": round(default_f_number, 2),
        "focal_mm": round(eff_focal_mm, 1),
        "eye": [round(float(x), 4) for x in cam_pos],
        "target": [round(float(x), 4) for x in target],
        "up": [round(float(x), 4) for x in up_cam],
        "orbit_radius": round(float(eff_radius), 4),
        "default_focus_depth": round(float(focus_d), 4),
        "focus_min": round(float(z_min), 4),
        "focus_max": round(float(z_max), 4),
        "scene_to_mm": round(float(scene_to_mm), 2),
        "exposure": 1.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--garden-ply", type=Path, required=True)
    ap.add_argument("--garden-colmap", type=Path, default=None)
    ap.add_argument("--bonsai-ply", type=Path, required=True)
    ap.add_argument("--bonsai-colmap", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("docs/scenes"))
    ap.add_argument("--max-splats", type=int, default=120000)
    args = ap.parse_args()

    scenes: List[Dict[str, Any]] = []
    scenes.append(
        export_one_scene(
            scene_id="garden",
            title="Mip-NeRF 360 · Garden",
            subtitle="Real Outdoor 3DGS (120k pruned)",
            ply_path=args.garden_ply,
            colmap_dir=args.garden_colmap,
            out_path=args.out_dir / "garden_120k.splat",
            max_splats=args.max_splats,
            cam_index=0,
            focus_quantile=32.0,
            default_lens="canon_ef50_f18",
            default_f_number=1.8,
        )
    )
    scenes.append(
        export_one_scene(
            scene_id="bonsai",
            title="Mip-NeRF 360 · Bonsai",
            subtitle="Real Indoor 3DGS (120k pruned)",
            ply_path=args.bonsai_ply,
            colmap_dir=args.bonsai_colmap,
            out_path=args.out_dir / "bonsai_120k.splat",
            max_splats=args.max_splats,
            cam_index=0,
            focus_quantile=35.0,
            default_lens="canon_ef85_f18",
            default_f_number=1.8,
        )
    )

    manifest = {
        "version": 1,
        "format": "splat32",
        "scenes": scenes,
    }
    mf_path = args.out_dir / "manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2))
    print(f"[export] Wrote {mf_path}")


if __name__ == "__main__":
    main()
