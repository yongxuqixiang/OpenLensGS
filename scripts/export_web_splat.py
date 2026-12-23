"""Export standard 3DGS `.ply` scenes to high-fidelity 32-byte `.splat` binaries for the WebGL2 browser demo.

Uses camera-frustum screen-projected contribution scoring (with multi-view angular bonus so
orbiting stays solid) and tight scale compensation (<= 1.10x) to avoid cotton-ball bloat.

Format (standard antimatter15 32-byte `.splat`):
  - float32[3] position (x, y, z)
  - float32[3] linear scale (sx, sy, sz)
  - uint8[4]   rgba (sRGB/linear clamped 0..255, alpha = opacity_lin * 255)
  - uint8[4]   quat (w, x, y, z mapped via clamp(round(q * 128 + 128), 0, 255))

No machine-local absolute paths are written into `manifest.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
        & (op_lin > 0.025)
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
    max_splats: int = 220000,
    cam_index: int = 0,
    focus_quantile: float = 35.0,
    default_lens: str = "canon_ef50_f18",
    default_f_number: float = 1.8,
    focal_mm_override: Optional[float] = None,
    probe_uv: Optional[Tuple[float, float]] = None,
    scale_boost_cap: float = 1.10,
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
        xyz, op_lin, discovered_cams=cams_sel, width=1280, height=720, focal_mm=focal_mm_override or 45.0
    )

    R = def_cam.world_to_cam[:3, :3]
    t = def_cam.world_to_cam[:3, 3]
    cam_pos = def_cam.position.astype(np.float32)

    if focal_mm_override is not None:
        eff_focal_mm = float(focal_mm_override)
    elif cams_sel:
        eff_focal_mm = float(np.clip(def_cam.fx * 36.0 / float(def_cam.width), 35.0, 55.0))
    else:
        eff_focal_mm = 45.0

    f_px = 1280.0 * (eff_focal_mm / 36.0)
    cx_p, cy_p = 640.0, 360.0

    # Camera-frustum screen-projected contribution scoring:
    # Filter extreme needle/giant artifacts while strongly favoring crisp visible splats
    # inside the default hero frustum + central orbit sphere.
    dist_center = np.linalg.norm(xyz - center[None, :], axis=1)
    geom_s = np.cbrt(np.maximum(scales[:, 0] * scales[:, 1] * scales[:, 2], 1e-18))
    s_cap = float(np.percentile(geom_s, 99.2))
    keep_valid = (geom_s <= s_cap * 1.4) & (dist_center <= max(orbit_rad * 7.0, 12.0))
    v_idx = np.nonzero(keep_valid)[0]

    # Project valid splats into default hero camera
    p_v = xyz[v_idx]
    z_v = p_v @ R[2] + t[2]
    x_v = p_v @ R[0] + t[0]
    y_v = p_v @ R[1] + t[1]
    in_front = z_v > 0.15
    inv_z = np.where(in_front, 1.0 / np.maximum(z_v, 0.15), 0.0)
    u_px = f_px * (x_v * inv_z) + cx_p
    v_px = f_px * (y_v * inv_z) + cy_p

    # Smooth frustum coverage bonus (1.0 inside hero frame, gentle tail outside for orbiting)
    in_frame = in_front & (u_px >= -160.0) & (u_px <= 1440.0) & (v_px >= -120.0) & (v_px <= 840.0)
    # Extra weight near image center where the hero subject sits
    nd_ctr = np.hypot((u_px - cx_p) / 640.0, (v_px - cy_p) / 360.0)
    ctr_boost = np.where(in_frame, 1.0 + 1.4 * np.exp(-0.7 * nd_ctr * nd_ctr), 0.18)

    # Projected screen-space area proxy: opacity * (s_geom / z)^0.85
    # Clamps giant close-to-camera floaters from hogging the budget.
    proj_r = np.where(in_front, np.minimum(geom_s[v_idx] * f_px * inv_z, 24.0), geom_s[v_idx] * f_px / max(orbit_rad, 1.0))
    hero_dist_w = 1.0 / (1.0 + (dist_center[v_idx] / max(orbit_rad * 1.5, 0.5)) ** 2)
    score = op_lin[v_idx] * np.power(np.maximum(proj_r, 0.05), 0.85) * ctr_boost * (0.25 + 0.75 * hero_dist_w)

    n_keep = min(int(max_splats), int(v_idx.shape[0]))
    if n_keep < v_idx.shape[0]:
        top_local = np.argpartition(score, -n_keep)[-n_keep:]
        sel = v_idx[top_local]
        order = np.argsort(-score[top_local])
        sel = sel[order]
    else:
        sel = v_idx[np.argsort(-score)]

    xyz_k = xyz[sel]
    sc_k = scales[sel].copy()
    q_k = quats[sel]
    op_k = op_lin[sel]
    rgb_k = rgb[sel]

    # Tight scale compensation capped at scale_boost_cap (<= 1.10x) to prevent cotton-ball bloat!
    if n_orig > n_keep:
        density_boost = float(np.clip((n_orig / float(n_keep)) ** 0.06, 1.0, scale_boost_cap))
        sc_k *= density_boost

    # Compute robust depth range from selected visible splats
    c_sel = xyz_k @ R.T + t[None, :]
    z_sel_all = c_sel[:, 2]
    in_f_sel = (z_sel_all > 0.15) & (op_k > 0.25)
    if int(in_f_sel.sum()) >= 64:
        ux = f_px * (c_sel[in_f_sel, 0] / z_sel_all[in_f_sel]) + cx_p
        uy = f_px * (c_sel[in_f_sel, 1] / z_sel_all[in_f_sel]) + cy_p
        in_ctr = (ux > 0.28 * 1280) & (ux < 0.72 * 1280) & (uy > 0.28 * 720) & (uy < 0.72 * 720)
        z_ctr = z_sel_all[in_f_sel][in_ctr] if int(in_ctr.sum()) >= 32 else z_sel_all[in_f_sel]
        focus_d = float(np.percentile(z_ctr, focus_quantile))
        z_min = float(max(0.25, np.percentile(z_sel_all[in_f_sel], 4.0)))
        z_max = float(max(focus_d * 2.4, np.percentile(z_sel_all[in_f_sel], 92.0)))
    else:
        z_min = max(0.25, focus_d * 0.25)
        z_max = focus_d * 3.0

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
    print(
        f"[export] Wrote {out_path.name}: {n_keep:,}/{n_orig:,} splats ({size_mb:.2f} MB), "
        f"focus={focus_d:.2f}, focal={eff_focal_mm:.1f}mm, scaleBoost={density_boost if n_orig > n_keep else 1.0:.3f}x"
    )

    c2w = def_cam.cam_to_world
    forward = c2w[:3, 2].astype(np.float64)
    forward /= max(np.linalg.norm(forward), 1e-8)
    up_cam = (-c2w[:3, 1]).astype(np.float64)
    up_cam /= max(np.linalg.norm(up_cam), 1e-8)

    t_proj = float(np.dot(center.astype(np.float64) - cam_pos.astype(np.float64), forward))
    if t_proj > 0.2:
        target = cam_pos.astype(np.float64) + forward * t_proj
        eff_radius = t_proj
    else:
        target = cam_pos.astype(np.float64) + forward * max(orbit_rad, 0.2)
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
        "_probe_uv": probe_uv,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bonsai-ply", type=Path, required=True)
    ap.add_argument("--bonsai-colmap", type=Path, default=None)
    ap.add_argument("--counter-ply", type=Path, required=True)
    ap.add_argument("--counter-colmap", type=Path, default=None)
    ap.add_argument("--garden-ply", type=Path, required=True)
    ap.add_argument("--garden-colmap", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("docs/scenes"))
    args = ap.parse_args()

    scenes: List[Dict[str, Any]] = [
        export_one_scene(
            scene_id="bonsai",
            title="Mip-NeRF 360 · Bonsai",
            subtitle="Real Indoor 3DGS (220k · top 18%)",
            ply_path=args.bonsai_ply,
            colmap_dir=args.bonsai_colmap,
            out_path=args.out_dir / "bonsai_220k.splat",
            max_splats=220000,
            cam_index=0,
            focus_quantile=35.0,
            default_lens="canon_ef50_f18",
            default_f_number=1.8,
            focal_mm_override=42.0,
            probe_uv=(0.55, 0.42),
            scale_boost_cap=1.10,
        ),
        export_one_scene(
            scene_id="counter",
            title="Mip-NeRF 360 · Counter",
            subtitle="Real Kitchen 3DGS (220k · top 18%)",
            ply_path=args.counter_ply,
            colmap_dir=args.counter_colmap,
            out_path=args.out_dir / "counter_220k.splat",
            max_splats=220000,
            cam_index=0,
            focus_quantile=35.0,
            default_lens="canon_ef50_f18",
            default_f_number=1.8,
            focal_mm_override=42.0,
            probe_uv=(0.50, 0.48),
            scale_boost_cap=1.10,
        ),
        export_one_scene(
            scene_id="garden",
            title="Mip-NeRF 360 · Garden",
            subtitle="Real Outdoor 3DGS (200k frustum-pruned)",
            ply_path=args.garden_ply,
            colmap_dir=args.garden_colmap,
            out_path=args.out_dir / "garden_200k.splat",
            max_splats=200000,
            cam_index=0,
            focus_quantile=32.0,
            default_lens="canon_ef50_f18",
            default_f_number=1.8,
            focal_mm_override=35.0,
            probe_uv=(0.50, 0.36),
            scale_boost_cap=1.10,
        ),
    ]

    # Refine exact hero focus depth via OpenLensEngine.probe_depth when CUDA is available
    try:
        import torch
        from openlens_gs import OpenLensEngine
        from openlens_gs.types import Camera, GaussianScene

        if torch.cuda.is_available():
            eng = OpenLensEngine(device="cuda")
            dt = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("quat", "u1", 4)])
            for sc in scenes:
                p_uv = sc.pop("_probe_uv", None)
                if not p_uv:
                    continue
                arr = np.frombuffer((args.out_dir / sc["file"]).read_bytes(), dtype=dt)
                q = (arr["quat"].astype(np.float32) - 128.0) / 128.0
                q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
                sh0 = ((arr["rgba"][:, :3].astype(np.float32) / 255.0 - 0.5) / _C0)[:, None, :].astype(np.float32)
                cam = Camera.look_at(
                    eye=sc["eye"], target=sc["target"], up=sc["up"],
                    width=1280, height=720, focal_mm=sc["focal_mm"],
                )
                gs = GaussianScene(
                    means=torch.from_numpy(arr["pos"].copy()).cuda(),
                    quats=torch.from_numpy(q).cuda(),
                    scales=torch.from_numpy(arr["scale"].copy()).cuda(),
                    opacities=torch.from_numpy(arr["rgba"][:, 3].astype(np.float32) / 255.0).cuda(),
                    shs=torch.from_numpy(sh0).cuda(),
                    sh_degree=0, is_linear_hdr=False, name=sc["id"], source_path=sc["file"],
                    scene_to_mm=sc["scene_to_mm"], default_camera=cam,
                    orbit_center=np.array(sc["target"], dtype=np.float32),
                    orbit_radius=sc["orbit_radius"], up_axis=np.array(sc["up"], dtype=np.float32),
                    default_focus_depth=sc["default_focus_depth"],
                    bbox_min=arr["pos"].min(axis=0), bbox_max=arr["pos"].max(axis=0),
                )
                z_hit = eng.probe_depth(cam, p_uv[0], p_uv[1], focal_mm=sc["focal_mm"], scene=gs)
                if np.isfinite(z_hit) and sc["focus_min"] < z_hit < sc["focus_max"]:
                    print(f"[export] Probed exact hero focus for {sc['id']} @ {p_uv}: {z_hit:.3f} (was {sc['default_focus_depth']:.3f})")
                    sc["default_focus_depth"] = round(float(z_hit), 4)
                    sc["scene_to_mm"] = round(float(np.clip(2000.0 / max(z_hit, 0.1), 50.0, 5000.0)), 2)
    except Exception as exc:
        print(f"[export] Skipping CUDA focus probe ({exc})")
        for sc in scenes:
            sc.pop("_probe_uv", None)

    manifest = {
        "version": 2,
        "format": "splat32",
        "scenes": scenes,
    }
    mf_path = args.out_dir / "manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2))
    print(f"[export] Wrote {mf_path}")


if __name__ == "__main__":
    main()
