"""Export explicit (non-anchor) 360-degree panorama 3DGS `.ply` models to compact `.splat.gz` binaries.

Key quality features:
  - Full Spherical Harmonics degree-3 (SH0-SH3) view-dependent color baking from the hero camera
    so sunlit reflections, bronze highlights, sky gradients, and glass facades stay faithful.
  - Zero scale bloat (`scale_boost = 1.00x`): keeps exact trained Gaussian covariances.
  - Frustum + hero-distance importance retention (default 400k of ~585k splats).
  - Gzip compression (`.splat.gz`) decoded natively in browsers via `DecompressionStream('gzip')`.
  - Exact hero subject focus & orbit-target locking via `OpenLensEngine.probe_depth`.

Zero machine-local absolute paths are written into `manifest.json`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from plyfile import PlyData

from openlens_gs.io.scene_loader import _C0, read_inria_cameras_json
from openlens_gs.types import Camera


def load_ply_sh3_arrays(ply_path: Path) -> Dict[str, Any]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    props = {p.name for p in v.properties}

    xyz = np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], axis=1).astype(np.float32)
    n_pts = xyz.shape[0]

    if "opacity" in props:
        op_raw = np.asarray(v["opacity"], dtype=np.float32)
        op_lin = 1.0 / (1.0 + np.exp(-np.clip(op_raw, -30.0, 30.0)))
    else:
        op_lin = np.full((n_pts,), 0.9, dtype=np.float32)

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(props):
        f_dc = np.stack(
            [np.asarray(v["f_dc_0"]), np.asarray(v["f_dc_1"]), np.asarray(v["f_dc_2"])], axis=1
        ).astype(np.float32)[:, None, :]
        rest_names = sorted([p.name for p in v.properties if p.name.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
        if len(rest_names) >= 3 and len(rest_names) % 3 == 0:
            k_rest = len(rest_names) // 3
            deg_cand = int(round(math.sqrt(k_rest + 1) - 1))
            if (deg_cand + 1) ** 2 - 1 == k_rest:
                f_rest_flat = np.stack([np.asarray(v[nm], dtype=np.float32) for nm in rest_names], axis=1)
                f_rest = f_rest_flat.reshape(-1, 3, k_rest).transpose(0, 2, 1)
                if deg_cand > 3:
                    f_rest = f_rest[:, :15, :]
                    deg_cand = 3
                shs = np.concatenate([f_dc, f_rest], axis=1)
                sh_degree = deg_cand
            else:
                shs, sh_degree = f_dc, 0
        else:
            shs, sh_degree = f_dc, 0
    else:
        shs = np.zeros((n_pts, 1, 3), dtype=np.float32)
        sh_degree = 0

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
        quats = np.zeros((n_pts, 4), dtype=np.float32)
        quats[:, 0] = 1.0

    finite = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quats).all(axis=1)
        & np.isfinite(op_lin)
        & np.isfinite(shs[:, 0, :]).all(axis=1)
        & (op_lin > 0.035)
    )
    return {
        "xyz": xyz[finite],
        "scales": scales[finite],
        "quats": quats[finite],
        "op_lin": op_lin[finite],
        "shs": shs[finite],
        "sh_degree": sh_degree,
    }


def eval_sh3_rgb(xyz: np.ndarray, shs: np.ndarray, sh_degree: int, cam_pos: np.ndarray) -> np.ndarray:
    """Evaluate SH0-SH3 exact coefficients matching `openlens_gs/cuda/ops.py` lines 47-102."""
    K = shs.shape[1]
    res = _C0 * shs[:, 0, :]

    if sh_degree >= 1 and K >= 4:
        d = xyz - cam_pos[None, :]
        inv_n = 1.0 / np.sqrt(np.sum(d * d, axis=1, keepdims=True) + 1e-12)
        d = d * inv_n
        x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]

        res = res + (
            -0.48860251190292 * y * shs[:, 1, :]
            + 0.48860251190292 * z * shs[:, 2, :]
            - 0.48860251190292 * x * shs[:, 3, :]
        )

        if sh_degree >= 2 and K >= 9:
            z2 = z * z
            f_tmp0b = -1.092548430592079 * z
            f_c1 = x * x - y * y
            f_s1 = 2.0 * x * y
            res = res + (
                0.5462742152960395 * f_s1 * shs[:, 4, :]
                + f_tmp0b * y * shs[:, 5, :]
                + (0.9461746957575601 * z2 - 0.3153915652525201) * shs[:, 6, :]
                + f_tmp0b * x * shs[:, 7, :]
                + 0.5462742152960395 * f_c1 * shs[:, 8, :]
            )

            if sh_degree >= 3 and K >= 16:
                f_tmp0c = -2.285228997322329 * z2 + 0.4570457994644658
                f_tmp1b = 1.445305721320277 * z
                f_c2 = x * f_c1 - y * f_s1
                f_s2 = x * f_s1 + y * f_c1
                res = res + (
                    -0.5900435899266435 * f_s2 * shs[:, 9, :]
                    + f_tmp1b * f_s1 * shs[:, 10, :]
                    + f_tmp0c * y * shs[:, 11, :]
                    + z * (1.865881662950577 * z2 - 1.119528997770346) * shs[:, 12, :]
                    + f_tmp0c * x * shs[:, 13, :]
                    + f_tmp1b * f_c1 * shs[:, 14, :]
                    - 0.5900435899266435 * f_c2 * shs[:, 15, :]
                )

    return np.clip(res + 0.5, 0.0, 1.0).astype(np.float32)


def export_pano_scene(
    *,
    scene_id: str,
    title: str,
    subtitle: str,
    run_dir: Path,
    out_path: Path,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    look_at_center: bool = False,
    focal_mm: float = 38.0,
    max_splats: int = 400000,
    cam_index: Optional[int] = None,
    default_lens: str = "canon_ef50_f18",
    default_f_number: float = 1.8,
    probe_uv: Tuple[float, float] = (0.50, 0.45),
    eng: Any = None,
) -> Dict[str, Any]:
    ply_path = run_dir / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    cams = read_inria_cameras_json(run_dir / "cameras.json")
    if not cams:
        raise RuntimeError(f"No cameras.json in {run_dir}")

    print(f"[export] Loading {scene_id} from {run_dir.name} ...")
    arr = load_ply_sh3_arrays(ply_path)
    xyz, scales, quats, op_lin, shs, sh_deg = (
        arr["xyz"], arr["scales"], arr["quats"], arr["op_lin"], arr["shs"], arr["sh_degree"]
    )
    n_orig = int(xyz.shape[0])

    ci = (len(cams) // 2) if cam_index is None else max(0, min(len(cams) - 1, cam_index))
    c0 = cams[ci]
    c2w = c0.cam_to_world
    eye = c2w[:3, 3].astype(np.float64)
    up = np.mean([-c.cam_to_world[:3, 1] for c in cams[:64]], axis=0).astype(np.float64)
    up /= max(np.linalg.norm(up), 1e-8)

    if look_at_center:
        pos_all = np.stack([c.cam_to_world[:3, 3] for c in cams], axis=0).astype(np.float64)
        center = np.median(pos_all, axis=0)
        fwd0 = center - eye
        fwd0 -= np.dot(fwd0, up) * up
        if np.linalg.norm(fwd0) < 1e-4:
            fwd0 = c2w[:3, 2].astype(np.float64)
            fwd0 -= np.dot(fwd0, up) * up
    else:
        fwd0 = c2w[:3, 2].astype(np.float64)
        fwd0 -= np.dot(fwd0, up) * up
    fwd0 /= max(np.linalg.norm(fwd0), 1e-8)
    right0 = np.cross(fwd0, up)
    right0 /= max(np.linalg.norm(right0), 1e-8)

    yrad = math.radians(yaw_deg)
    prad = math.radians(pitch_deg)
    fwd = math.cos(yrad) * fwd0 + math.sin(yrad) * right0
    fwd = fwd * math.cos(prad) + up * math.sin(prad)
    fwd /= max(np.linalg.norm(fwd), 1e-8)

    cam_hero = Camera.look_at(eye=eye, target=eye + fwd * 8.0, up=up, width=1280, height=720, focal_mm=focal_mm)
    R = cam_hero.world_to_cam[:3, :3]
    t = cam_hero.world_to_cam[:3, 3]
    f_px = 1280.0 * (focal_mm / 36.0)

    # Smart retention scoring keeping hero vista razor sharp + full 360 surround solid (ZERO scale bloat!)
    geom_s = np.cbrt(np.maximum(scales[:, 0] * scales[:, 1] * scales[:, 2], 1e-18))
    dist_eye = np.linalg.norm(xyz - eye[None, :].astype(np.float32), axis=1)
    s_cap = float(np.percentile(geom_s, 99.6))
    valid = (geom_s <= s_cap * 1.5) & (dist_eye >= 0.25)
    v_idx = np.nonzero(valid)[0]

    p_v = xyz[v_idx]
    z_v = p_v @ R[2] + t[2]
    x_v = p_v @ R[0] + t[0]
    y_v = p_v @ R[1] + t[1]
    in_front = z_v > 0.2
    inv_z = np.where(in_front, 1.0 / np.maximum(z_v, 0.2), 0.0)
    u_px = f_px * (x_v * inv_z) + 640.0
    v_px = f_px * (y_v * inv_z) + 360.0
    in_frame = in_front & (u_px >= -200.0) & (u_px <= 1480.0) & (v_px >= -160.0) & (v_px <= 880.0)

    # Mild hero boost (1.0 in frame vs 0.42 behind) keeps full 360° orbit dense while prioritizing front vista
    frustum_w = np.where(in_frame, 1.0, 0.42)
    proj_r = np.minimum(geom_s[v_idx] * f_px / np.maximum(dist_eye[v_idx], 0.5), 32.0)
    score = op_lin[v_idx] * np.power(np.maximum(proj_r, 0.05), 0.72) * frustum_w

    n_keep = min(int(max_splats), int(v_idx.shape[0]))
    if n_keep < v_idx.shape[0]:
        top_local = np.argpartition(score, -n_keep)[-n_keep:]
        sel = v_idx[top_local]
        sel = sel[np.argsort(-score[top_local])]
    else:
        sel = v_idx[np.argsort(-score)]

    xyz_k = xyz[sel]
    sc_k = scales[sel]  # EXACT 1.000x trained scales — zero cotton-ball bloat!
    q_k = quats[sel]
    op_k = op_lin[sel]
    rgb_k = eval_sh3_rgb(xyz_k, shs[sel], sh_deg, eye.astype(np.float32))

    # Pack standard 32-byte .splat & compress with gzip level 6
    dtype = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("quat", "u1", 4)])
    buf = np.empty(n_keep, dtype=dtype)
    buf["pos"] = xyz_k
    buf["scale"] = sc_k
    rgba = np.empty((n_keep, 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(rgb_k * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = np.clip(np.round(op_k * 255.0), 0, 255).astype(np.uint8)
    buf["rgba"] = rgba
    buf["quat"] = np.clip(np.round(q_k * 128.0 + 128.0), 0, 255).astype(np.uint8)

    raw_bytes = buf.tobytes()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(gz_bytes)
    gz_mb = len(gz_bytes) / (1024.0 * 1024.0)
    raw_mb = len(raw_bytes) / (1024.0 * 1024.0)

    # Depth stats & exact hero subject focus lock via OpenLensEngine.probe_depth
    c_sel = xyz_k @ R.T + t[None, :]
    z_sel = c_sel[:, 2]
    in_f = (z_sel > 0.2) & (op_k > 0.25)
    z_min = float(max(0.5, np.percentile(z_sel[in_f], 3.0)))
    z_max = float(max(12.0, np.percentile(z_sel[in_f], 88.0)))
    focus_d = float(np.percentile(z_sel[in_f], 28.0))

    if eng is not None:
        import torch
        from openlens_gs.types import GaussianScene

        sh0 = ((rgb_k - 0.5) / _C0)[:, None, :].astype(np.float32)
        gs = GaussianScene(
            means=torch.from_numpy(xyz_k.copy()).cuda(),
            quats=torch.from_numpy(q_k.copy()).cuda(),
            scales=torch.from_numpy(sc_k.copy()).cuda(),
            opacities=torch.from_numpy(op_k.copy()).cuda(),
            shs=torch.from_numpy(sh0).cuda(),
            sh_degree=0, is_linear_hdr=False, name=scene_id, source_path=out_path.name,
            scene_to_mm=float(np.clip(2000.0 / max(focus_d, 0.2), 20.0, 2000.0)),
            default_camera=cam_hero,
            orbit_center=(eye + fwd * focus_d).astype(np.float32),
            orbit_radius=focus_d, up_axis=up.astype(np.float32),
            default_focus_depth=focus_d,
            bbox_min=xyz_k.min(axis=0), bbox_max=xyz_k.max(axis=0),
        )
        z_hit = eng.probe_depth(cam_hero, probe_uv[0], probe_uv[1], focal_mm=focal_mm, scene=gs)
        if np.isfinite(z_hit) and 0.4 < z_hit < z_max:
            focus_d = float(z_hit)
        del gs
        torch.cuda.empty_cache()

    target = eye + fwd * max(focus_d, 1.0)
    z_min = float(max(0.5, min(z_min, focus_d * 0.35)))
    z_max = float(max(z_max, focus_d * 3.2))
    scene_to_mm = float(np.clip(2000.0 / max(focus_d, 0.2), 20.0, 2000.0))

    print(
        f"[export] Wrote {out_path.name}: {n_keep:,}/{n_orig:,} splats (SH{sh_deg} baked, 1.00x scale) | "
        f"{raw_mb:.2f} MB raw -> {gz_mb:.2f} MB gzip | focus={focus_d:.2f} range=[{z_min:.2f}, {z_max:.2f}] s2mm={scene_to_mm:.1f}"
    )

    return {
        "id": scene_id,
        "title": title,
        "subtitle": subtitle,
        "file": out_path.name,
        "compressed": "gzip",
        "num_splats": n_keep,
        "source_splats": n_orig,
        "size_mb": round(gz_mb, 2),
        "raw_mb": round(raw_mb, 2),
        "is_linear_hdr": False,
        "default_lens": default_lens,
        "default_f_number": round(default_f_number, 2),
        "focal_mm": round(focal_mm, 1),
        "eye": [round(float(x), 4) for x in eye],
        "target": [round(float(x), 4) for x in target],
        "up": [round(float(x), 4) for x in up],
        "orbit_radius": round(float(focus_d), 4),
        "default_focus_depth": round(float(focus_d), 4),
        "focus_min": round(float(z_min), 4),
        "focus_max": round(float(z_max), 4),
        "scene_to_mm": round(float(scene_to_mm), 2),
        "exposure": 1.0,
    }


def export_mcmc_indoor_scene(
    *,
    scene_id: str,
    title: str,
    subtitle: str,
    ckpt_path: Path,
    colmap_dir: Path,
    out_path: Path,
    cam_index: int,
    dpitch_deg: float = 0.0,
    dyaw_deg: float = 0.0,
    pull_back: float = 0.0,
    focal_mm: float = 34.0,
    max_splats: int = 380000,
    default_lens: str = "canon_ef50_f18",
    default_f_number: float = 1.8,
    probe_uv: Tuple[float, float] = (0.50, 0.50),
    exposure: float = 1.0,
    eng: Any = None,
) -> Dict[str, Any]:
    """Export a gsplat 3DGS-MCMC indoor checkpoint (`ckpt_29999_rank0.pt`) to `.splat.gz`."""
    import torch
    from datasets.colmap import Parser

    print(f"[export] Loading MCMC indoor scene {scene_id} from {ckpt_path.name} ...")
    parser = Parser(data_dir=str(colmap_dir), factor=1, normalize=True, test_every=8)
    c2ws = parser.camtoworlds
    up_g = np.mean([-c[:3, 1] for c in c2ws], axis=0).astype(np.float64)
    up_g /= max(np.linalg.norm(up_g), 1e-8)

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sp = ck["splats"]
    xyz = sp["means"].detach().float().numpy().astype(np.float32)
    scales = np.exp(np.clip(sp["scales"].detach().float().numpy(), -16.0, 9.0)).astype(np.float32)
    quats = sp["quats"].detach().float().numpy().astype(np.float32)
    qn = np.linalg.norm(quats, axis=1, keepdims=True)
    bad = qn[:, 0] < 1e-8
    if np.any(bad):
        quats[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        qn[bad] = 1.0
    quats = (quats / qn).astype(np.float32)
    op_raw = sp["opacities"].detach().float().numpy().reshape(-1)
    op_lin = (1.0 / (1.0 + np.exp(-np.clip(op_raw, -30.0, 30.0)))).astype(np.float32)
    sh0 = sp["sh0"].detach().float().numpy().astype(np.float32)
    shN = sp["shN"].detach().float().numpy().astype(np.float32)
    shs = np.concatenate([sh0, shN], axis=1)
    sh_deg = int(round(math.sqrt(shs.shape[1]) - 1))
    n_orig = int(xyz.shape[0])

    ci = max(0, min(len(c2ws) - 1, cam_index))
    c2w = c2ws[ci]
    eye = c2w[:3, 3].astype(np.float64)
    fwd = c2w[:3, 2].astype(np.float64)
    cam_up0 = -c2w[:3, 1].astype(np.float64)
    fwd /= max(np.linalg.norm(fwd), 1e-8)
    cam_up0 /= max(np.linalg.norm(cam_up0), 1e-8)
    right = np.cross(fwd, cam_up0)
    right /= max(np.linalg.norm(right), 1e-8)

    if abs(dyaw_deg) > 1e-4:
        yrad = math.radians(dyaw_deg)
        fwd = math.cos(yrad) * fwd + math.sin(yrad) * right
        fwd /= max(np.linalg.norm(fwd), 1e-8)
        right = np.cross(fwd, cam_up0)
        right /= max(np.linalg.norm(right), 1e-8)
    if abs(dpitch_deg) > 1e-4:
        prad = math.radians(dpitch_deg)
        fwd = math.cos(prad) * fwd + math.sin(prad) * cam_up0
        fwd /= max(np.linalg.norm(fwd), 1e-8)
    if abs(pull_back) > 1e-4:
        eye = eye - fwd * pull_back

    cam_hero = Camera.look_at(eye=eye, target=eye + fwd * 2.5, up=up_g, width=1280, height=720, focal_mm=focal_mm)
    R = cam_hero.world_to_cam[:3, :3]
    t = cam_hero.world_to_cam[:3, 3]
    f_px = 1280.0 * (focal_mm / 36.0)

    finite = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quats).all(axis=1)
        & np.isfinite(op_lin)
        & np.isfinite(shs[:, 0, :]).all(axis=1)
        & (op_lin > 0.035)
    )
    geom_s = np.cbrt(np.maximum(scales[:, 0] * scales[:, 1] * scales[:, 2], 1e-18))
    dist_eye = np.linalg.norm(xyz - eye[None, :].astype(np.float32), axis=1)
    valid = finite & (dist_eye >= 0.08)
    v_idx = np.nonzero(valid)[0]

    p_v = xyz[v_idx]
    z_v = p_v @ R[2] + t[2]
    x_v = p_v @ R[0] + t[0]
    y_v = p_v @ R[1] + t[1]
    in_front = z_v > 0.08
    inv_z = np.where(in_front, 1.0 / np.maximum(z_v, 0.08), 0.0)
    u_px = f_px * (x_v * inv_z) + 640.0
    v_px = f_px * (y_v * inv_z) + 360.0
    in_frame = in_front & (u_px >= -200.0) & (u_px <= 1480.0) & (v_px >= -160.0) & (v_px <= 880.0)

    frustum_w = np.where(in_frame, 1.0, 0.35)
    proj_r = np.minimum(geom_s[v_idx] * f_px / np.maximum(dist_eye[v_idx], 0.2), 36.0)
    score = op_lin[v_idx] * np.power(np.maximum(proj_r, 0.05), 0.72) * frustum_w

    n_keep = min(int(max_splats), int(v_idx.shape[0]))
    if n_keep < v_idx.shape[0]:
        top_local = np.argpartition(score, -n_keep)[-n_keep:]
        sel = v_idx[top_local]
        sel = sel[np.argsort(-score[top_local])]
    else:
        sel = v_idx[np.argsort(-score)]

    xyz_k = xyz[sel]
    sc_k = scales[sel]
    q_k = quats[sel]
    op_k = op_lin[sel]
    rgb_k = eval_sh3_rgb(xyz_k, shs[sel], sh_deg, eye.astype(np.float32))

    dtype = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("quat", "u1", 4)])
    buf = np.empty(n_keep, dtype=dtype)
    buf["pos"] = xyz_k
    buf["scale"] = sc_k
    rgba = np.empty((n_keep, 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(rgb_k * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = np.clip(np.round(op_k * 255.0), 0, 255).astype(np.uint8)
    buf["rgba"] = rgba
    buf["quat"] = np.clip(np.round(q_k * 128.0 + 128.0), 0, 255).astype(np.uint8)

    raw_bytes = buf.tobytes()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(gz_bytes)
    gz_mb = len(gz_bytes) / (1024.0 * 1024.0)
    raw_mb = len(raw_bytes) / (1024.0 * 1024.0)

    c_sel = xyz_k @ R.T + t[None, :]
    z_sel = c_sel[:, 2]
    in_f = (z_sel > 0.1) & (op_k > 0.25)
    z_min = float(max(0.2, np.percentile(z_sel[in_f], 2.0)))
    z_max = float(max(4.0, np.percentile(z_sel[in_f], 92.0)))
    focus_d = float(np.percentile(z_sel[in_f], 30.0))

    if eng is not None:
        from openlens_gs.types import GaussianScene

        sh0_b = ((rgb_k - 0.5) / _C0)[:, None, :].astype(np.float32)
        gs = GaussianScene(
            means=torch.from_numpy(xyz_k.copy()).cuda(),
            quats=torch.from_numpy(q_k.copy()).cuda(),
            scales=torch.from_numpy(sc_k.copy()).cuda(),
            opacities=torch.from_numpy(op_k.copy()).cuda(),
            shs=torch.from_numpy(sh0_b).cuda(),
            sh_degree=0, is_linear_hdr=False, name=scene_id, source_path=out_path.name,
            scene_to_mm=float(np.clip(2000.0 / max(focus_d, 0.2), 50.0, 4000.0)),
            default_camera=cam_hero,
            orbit_center=(eye + fwd * focus_d).astype(np.float32),
            orbit_radius=focus_d, up_axis=up_g.astype(np.float32),
            default_focus_depth=focus_d,
            bbox_min=xyz_k.min(axis=0), bbox_max=xyz_k.max(axis=0),
        )
        z_hit = eng.probe_depth(cam_hero, probe_uv[0], probe_uv[1], focal_mm=focal_mm, scene=gs)
        if np.isfinite(z_hit) and 0.2 < z_hit < z_max:
            focus_d = float(z_hit)
        del gs
        torch.cuda.empty_cache()

    target = eye + fwd * max(focus_d, 0.5)
    z_min = float(max(0.2, min(z_min, focus_d * 0.35)))
    z_max = float(max(z_max, focus_d * 3.5))
    scene_to_mm = float(np.clip(2000.0 / max(focus_d, 0.2), 50.0, 4000.0))

    print(
        f"[export] Wrote {out_path.name}: {n_keep:,}/{n_orig:,} splats (SH{sh_deg} baked, 1.00x scale) | "
        f"{raw_mb:.2f} MB raw -> {gz_mb:.2f} MB gzip | focus={focus_d:.2f} range=[{z_min:.2f}, {z_max:.2f}] s2mm={scene_to_mm:.1f}"
    )

    return {
        "id": scene_id,
        "title": title,
        "subtitle": subtitle,
        "file": out_path.name,
        "compressed": "gzip",
        "num_splats": n_keep,
        "source_splats": n_orig,
        "size_mb": round(gz_mb, 2),
        "raw_mb": round(raw_mb, 2),
        "is_linear_hdr": False,
        "default_lens": default_lens,
        "default_f_number": round(default_f_number, 2),
        "focal_mm": round(focal_mm, 1),
        "eye": [round(float(x), 4) for x in eye],
        "target": [round(float(x), 4) for x in target],
        "up": [round(float(x), 4) for x in up_g],
        "orbit_radius": round(float(focus_d), 4),
        "default_focus_depth": round(float(focus_d), 4),
        "focus_min": round(float(z_min), 4),
        "focus_max": round(float(z_max), 4),
        "scene_to_mm": round(float(scene_to_mm), 2),
        "exposure": round(float(exposure), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pano-iccv-root", type=Path, default=None, help="Root folder containing ray_spherical_gs/ and runs/ explicit panorama runs")
    ap.add_argument("--mcmc-root", type=Path, default=None, help="Root folder containing 3dgs_mcmc indoor ckpts (bonsai, room, kitchen)")
    ap.add_argument("--mip360-data-root", type=Path, default=None, help="Root folder containing Mip-NeRF 360 COLMAP scene dirs")
    ap.add_argument("--pano-root", type=Path, default=None, help="Optional root folder containing rar_rounding/ explicit 30k runs")
    ap.add_argument("--out-dir", type=Path, default=Path("docs/scenes"))
    ap.add_argument("--max-splats", type=int, default=380000)
    args = ap.parse_args()

    eng = None
    try:
        import torch
        from openlens_gs import OpenLensEngine
        if torch.cuda.is_available():
            eng = OpenLensEngine(device="cuda")
    except Exception as exc:
        print(f"[export] Probe skipped ({exc})")

    scenes: List[Dict[str, Any]] = []
    if args.pano_iccv_root is not None:
        pr = args.pano_iccv_root
        scenes.extend([
            export_pano_scene(
                scene_id="pano_barbershop",
                title="360° Indoor · Vintage Barbershop",
                subtitle="Spherical Ray 3DGS Pano (380k SH3 · 1.00×)",
                run_dir=pr / "ray_spherical_gs" / "vnext_research" / "runs" / "dirB_omnimv_s2d0" / "omniblender" / "barbershop",
                out_path=args.out_dir / "pano_barbershop_380k.splat.gz",
                cam_index=12,
                yaw_deg=90.0,
                pitch_deg=-4.0,
                focal_mm=30.0,
                max_splats=args.max_splats,
                default_lens="canon_ef50_f18",
                default_f_number=1.8,
                probe_uv=(0.50, 0.62),
                eng=eng,
            ),
            export_pano_scene(
                scene_id="pano_loft",
                title="360° Indoor · Industrial Loft Kitchen",
                subtitle="Spherical Ray 3DGS Pano (380k SH3 · 1.00×)",
                run_dir=pr / "ray_spherical_gs" / "vnext_research" / "runs" / "dirB_omnimv_s2d0" / "multicam_synthetic" / "loft_inside",
                out_path=args.out_dir / "pano_loft_380k.splat.gz",
                cam_index=42,
                yaw_deg=0.0,
                pitch_deg=-3.0,
                focal_mm=28.0,
                max_splats=args.max_splats,
                default_lens="canon_ef50_f18",
                default_f_number=1.8,
                probe_uv=(0.48, 0.66),
                eng=eng,
            ),
            export_pano_scene(
                scene_id="pano_classroom",
                title="360° Indoor · Vintage Classroom",
                subtitle="Spherical Ray 3DGS Pano (380k SH3 · 34.3 dB)",
                run_dir=pr / "ray_spherical_gs" / "runs" / "classroom",
                out_path=args.out_dir / "pano_classroom_380k.splat.gz",
                cam_index=30,
                look_at_center=True,
                pitch_deg=-12.0,
                focal_mm=28.0,
                max_splats=args.max_splats,
                default_lens="canon_ef50_f18",
                default_f_number=1.8,
                probe_uv=(0.58, 0.68),
                eng=eng,
            ),
            export_pano_scene(
                scene_id="pano_bistro",
                title="360° Alley · Bistro Square",
                subtitle="Spherical Ray 3DGS Pano (380k SH3 · 29.7 dB)",
                run_dir=pr / "runs" / "ours_v2_check" / "bistro_square",
                out_path=args.out_dir / "pano_bistro_380k.splat.gz",
                cam_index=25,
                yaw_deg=180.0,
                pitch_deg=0.0,
                focal_mm=30.0,
                max_splats=args.max_splats,
                default_lens="canon_ef50_f18",
                default_f_number=1.8,
                probe_uv=(0.64, 0.62),
                eng=eng,
            ),
        ])

    if args.mcmc_root is not None and args.mip360_data_root is not None:
        scenes.extend([
            export_mcmc_indoor_scene(
                scene_id="bonsai_indoor",
                title="Indoor Studio · LEGO Bonsai",
                subtitle="3DGS-MCMC Indoor (380k SH3 · 32.6 dB)",
                ckpt_path=args.mcmc_root / "bonsai" / "ckpts" / "ckpt_29999_rank0.pt",
                colmap_dir=args.mip360_data_root / "bonsai",
                out_path=args.out_dir / "bonsai_380k.splat.gz",
                cam_index=0,
                dpitch_deg=8.0,
                pull_back=0.25,
                focal_mm=30.0,
                max_splats=args.max_splats,
                default_lens="canon_ef50_f18",
                default_f_number=1.8,
                probe_uv=(0.56, 0.45),
                eng=eng,
            ),
            export_mcmc_indoor_scene(
                scene_id="room_indoor",
                title="Indoor Living Room · Grand Piano",
                subtitle="3DGS-MCMC Indoor (380k SH3 · 32.1 dB)",
                ckpt_path=args.mcmc_root / "room" / "ckpts" / "ckpt_29999_rank0.pt",
                colmap_dir=args.mip360_data_root / "room",
                out_path=args.out_dir / "room_380k.splat.gz",
                cam_index=112,
                focal_mm=30.0,
                max_splats=args.max_splats,
                default_lens="canon_ef50_f18",
                default_f_number=1.8,
                probe_uv=(0.45, 0.62),
                eng=eng,
            ),
            export_mcmc_indoor_scene(
                scene_id="kitchen_indoor",
                title="Indoor Kitchen · LEGO Bulldozer",
                subtitle="3DGS-MCMC Indoor (380k SH3 · 31.3 dB)",
                ckpt_path=args.mcmc_root / "kitchen" / "ckpts" / "ckpt_29999_rank0.pt",
                colmap_dir=args.mip360_data_root / "kitchen",
                out_path=args.out_dir / "kitchen_380k.splat.gz",
                cam_index=253,
                focal_mm=38.0,
                max_splats=args.max_splats,
                default_lens="canon_ef50_f18",
                default_f_number=1.8,
                probe_uv=(0.55, 0.50),
                eng=eng,
            ),
        ])
    else:
        old_mf = args.out_dir / "manifest.json"
        if old_mf.exists():
            prev = json.loads(old_mf.read_text())
            for s in prev.get("scenes", []):
                if s.get("id") in {"bonsai_indoor", "room_indoor", "kitchen_indoor"} and (args.out_dir / s["file"]).exists():
                    scenes.append(s)

    if args.pano_root is not None:
        scenes.append(
            export_pano_scene(
                scene_id="o_statuary",
                title="360° Town Square · Statuary",
                subtitle="Explicit Panorama 3DGS (350k SH3 · 1.00×)",
                run_dir=args.pano_root / "rar_rounding" / "O_statuary",
                out_path=args.out_dir / "o_statuary_350k.splat.gz",
                yaw_deg=90.0,
                pitch_deg=3.0,
                focal_mm=36.0,
                max_splats=350000,
                default_lens="canon_ef50_f18",
                default_f_number=1.8,
                probe_uv=(0.48, 0.45),
                eng=eng,
            )
        )

    manifest = {
        "version": 3,
        "format": "splat32_gzip",
        "scenes": scenes,
    }
    mf_path = args.out_dir / "manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[export] Wrote {mf_path} ({len(scenes)} scenes)")


if __name__ == "__main__":
    main()
