"""3DGS / 2DGS `.ply` and safe `.pt` scene loader with auto-orbit camera & focus estimation.

Compatibility Matrix:
  - Standard Inria 3DGS / gsplat / Nerfstudio / PostShot / SuperSplat / 3DGS-DR `.ply`
    (`x,y,z`, `f_dc_0..2`, optional `f_rest_*` SH0-SH3 [SH>=4 truncated to SH3 with warning],
    `opacity` [logit by default; pass `linear_opacity=True` for pre-activated opacities],
    `scale_0..2` [log-scale], `rot_0..3` [quaternions])
  - 2DGS / Ref-GS / Ref-Gaussian `.ply` (`scale_0..1` surfels approximated with thin `scale_2`)
  - Raw colored point clouds (`x,y,z` + `red,green,blue`)
  - Safe PyTorch `.pt` checkpoints (`weights_only=True` by default; `trust_checkpoint=True` opt-in)
"""
from __future__ import annotations

import json
import math
import os
import struct
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from plyfile import PlyData

from ..types import Camera, GaussianScene

_C0 = 0.28209479177387814


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1.0 - 2.0 * y * y - 2.0 * z * z, 2.0 * x * y - 2.0 * z * w, 2.0 * x * z + 2.0 * y * w],
            [2.0 * x * y + 2.0 * z * w, 1.0 - 2.0 * x * x - 2.0 * z * z, 2.0 * y * z - 2.0 * x * w],
            [2.0 * x * z - 2.0 * y * w, 2.0 * y * z + 2.0 * x * w, 1.0 - 2.0 * x * x - 2.0 * y * y],
        ],
        dtype=np.float64,
    )


def read_colmap_cameras(scene_dir: str | Path, data_factor: int = 1) -> List[Camera]:
    """Read COLMAP sparse/0/{cameras.bin, images.bin} into OpenCV Camera list."""
    sparse_dir = Path(scene_dir) / "sparse" / "0"
    cam_bin = sparse_dir / "cameras.bin"
    img_bin = sparse_dir / "images.bin"
    if not (cam_bin.exists() and img_bin.exists()):
        return []

    MODEL_NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5}
    cameras_raw: Dict[int, Tuple[int, int, int, np.ndarray]] = {}
    with open(cam_bin, "rb") as f:
        num_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            n_params = MODEL_NUM_PARAMS.get(model_id, 4)
            params = np.array(struct.unpack(f"<{n_params}d", f.read(8 * n_params)), dtype=np.float64)
            cameras_raw[cam_id] = (model_id, int(width), int(height), params)

    specs: List[Camera] = []
    with open(img_bin, "rb") as f:
        num_imgs = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_imgs):
            _img_id = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cam_id = struct.unpack("<i", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8", errors="ignore")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(num_pts2d * 24, os.SEEK_CUR)

            model_id, w0, h0, params = cameras_raw[cam_id]
            if model_id in (0, 2, 3):
                fx = fy = float(params[0])
                cx, cy = float(params[1]), float(params[2])
            else:
                fx, fy, cx, cy = float(params[0]), float(params[1]), float(params[2]), float(params[3])

            scale = 1.0 / max(float(data_factor), 1.0)
            w_new = max(1, int(round(w0 * scale)))
            h_new = max(1, int(round(h0 * scale)))

            R = _qvec2rotmat(qvec)
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = R.astype(np.float32)
            w2c[:3, 3] = tvec.astype(np.float32)

            specs.append(
                Camera(
                    name=name,
                    width=w_new,
                    height=h_new,
                    fx=fx * scale,
                    fy=fy * scale,
                    cx=cx * scale,
                    cy=cy * scale,
                    world_to_cam=w2c,
                )
            )

    specs.sort(key=lambda c: c.name)
    return specs


def read_inria_cameras_json(json_path: str | Path) -> List[Camera]:
    """Read Inria 3DGS / 3DGS-DR / Ref-GS exported `cameras.json`."""
    p = Path(json_path)
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    if not isinstance(data, list):
        return []
    cams: List[Camera] = []
    for i, item in enumerate(data):
        if "rotation" not in item or "position" not in item:
            continue
        R_c2w = np.asarray(item["rotation"], dtype=np.float64)
        pos = np.asarray(item["position"], dtype=np.float64)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R_c2w
        c2w[:3, 3] = pos
        w2c = np.linalg.inv(c2w).astype(np.float32)
        w = int(item.get("width", 1280))
        h = int(item.get("height", 720))
        fx = float(item.get("fx", w * 1.1))
        fy = float(item.get("fy", fx))
        cams.append(
            Camera(
                name=str(item.get("img_name", f"cam_{i:04d}")),
                width=w,
                height=h,
                fx=fx,
                fy=fy,
                cx=0.5 * w,
                cy=0.5 * h,
                world_to_cam=w2c,
            )
        )
    return cams


def read_blender_cameras(json_path: str | Path, width: int = 800, height: int = 800) -> List[Camera]:
    """Read NeRF Synthetic / Blender `transforms_*.json` into OpenCV Camera list."""
    p = Path(json_path)
    if not p.exists():
        return []
    meta = json.loads(p.read_text())
    frames = meta.get("frames", [])
    if not frames:
        return []
    w = int(meta.get("w", width))
    h = int(meta.get("h", height))
    if "fl_x" in meta:
        fx = float(meta["fl_x"])
        fy = float(meta.get("fl_y", fx))
    else:
        angle_x = float(meta.get("camera_angle_x", 0.691111207))
        fx = fy = float(0.5 * w / math.tan(0.5 * angle_x))
    cx = float(meta.get("cx", 0.5 * w))
    cy = float(meta.get("cy", 0.5 * h))

    cams: List[Camera] = []
    for i, fr in enumerate(frames):
        c2w = np.asarray(fr["transform_matrix"], dtype=np.float64).copy()
        c2w[:3, 1:3] *= -1.0  # OpenGL -> OpenCV
        w2c = np.linalg.inv(c2w).astype(np.float32)
        cams.append(
            Camera(
                name=Path(str(fr.get("file_path", f"frame_{i:04d}"))).name,
                width=w,
                height=h,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                world_to_cam=w2c,
            )
        )
    return cams


def discover_cameras(scene_path: str | Path) -> List[Camera]:
    """Auto-discover companion cameras (`cameras.json`, `transforms_test.json`, COLMAP `sparse/0`)."""
    p = Path(scene_path).resolve()
    search_dirs = [p.parent, p.parent.parent, p.parent.parent.parent]
    for d in search_dirs:
        if not d.exists():
            continue
        cj = d / "cameras.json"
        if cj.exists():
            cams = read_inria_cameras_json(cj)
            if cams:
                return cams
        for tj_name in ("transforms_test.json", "transforms_val.json", "transforms_train.json", "transforms.json"):
            tj = d / tj_name
            if tj.exists():
                cams = read_blender_cameras(tj)
                if cams:
                    return cams
        if (d / "sparse" / "0" / "cameras.bin").exists():
            cams = read_colmap_cameras(d)
            if cams:
                return cams
    return []


def estimate_auto_camera_and_scale(
    means_np: np.ndarray,
    opacities_np: np.ndarray,
    discovered_cams: Optional[List[Camera]] = None,
    width: int = 1280,
    height: int = 720,
    focal_mm: float = 50.0,
) -> Tuple[Camera, np.ndarray, float, np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Compute robust hero orbit camera, smart initial focus depth, and physical `scene_to_mm` scale."""
    n = means_np.shape[0]
    stride = max(1, n // 50000)
    pts = means_np[::stride]
    ops = opacities_np[::stride]

    high_op = ops > 0.25
    core = pts[high_op] if int(high_op.sum()) >= 64 else pts

    q15 = np.percentile(core, 15.0, axis=0).astype(np.float32)
    q85 = np.percentile(core, 85.0, axis=0).astype(np.float32)
    center = np.median(core, axis=0).astype(np.float32)
    extent = np.maximum(q85 - q15, 1e-3)
    diag = max(float(np.linalg.norm(extent)), 0.25)

    if discovered_cams and len(discovered_cams) > 0:
        ups = np.stack([-c.cam_to_world[:3, 1] for c in discovered_cams[:64]], axis=0)
        up_mean = ups.mean(axis=0)
        up_norm = float(np.linalg.norm(up_mean))
        up_axis = (up_mean / up_norm).astype(np.float32) if up_norm > 1e-3 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

        cam0 = discovered_cams[0].resized(width, height)
        R = cam0.world_to_cam[:3, :3]
        t = cam0.world_to_cam[:3, 3]
        cam_pts = core @ R.T + t[None, :]
        z_pos = cam_pts[:, 2]
        in_front = z_pos > 0.05
        if int(in_front.sum()) >= 32:
            uv_x = cam0.fx * (cam_pts[in_front, 0] / z_pos[in_front]) + cam0.cx
            uv_y = cam0.fy * (cam_pts[in_front, 1] / z_pos[in_front]) + cam0.cy
            in_ctr = (
                (uv_x > 0.25 * width) & (uv_x < 0.75 * width) &
                (uv_y > 0.25 * height) & (uv_y < 0.75 * height)
            )
            z_sel = z_pos[in_front][in_ctr] if int(in_ctr.sum()) >= 16 else z_pos[in_front]
            focus_depth = float(np.percentile(z_sel, 35.0))
        else:
            focus_depth = float(np.linalg.norm(center - cam0.position))
        orbit_radius = max(float(np.linalg.norm(center - cam0.position)), 0.25 * diag)
        default_cam = cam0
    else:
        up_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32) if extent[2] < 1.5 * max(extent[0], extent[1]) else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        orbit_radius = max(1.65 * diag, 0.5)
        default_cam = Camera.from_orbit(
            center=center,
            radius=orbit_radius,
            yaw_deg=35.0,
            pitch_deg=18.0,
            up=up_axis,
            width=width,
            height=height,
            focal_mm=focal_mm,
            name="auto_orbit",
        )
        focus_depth = orbit_radius

    focus_depth = max(focus_depth, 0.1)
    scene_to_mm = float(np.clip(2000.0 / focus_depth, 5.0, 10000.0))
    return default_cam, center, float(orbit_radius), up_axis, float(focus_depth), scene_to_mm, q15, q85


def load_ply_scene(
    ply_path: str | Path,
    device: str | torch.device = "cuda",
    width: int = 1280,
    height: int = 720,
    scene_to_mm: Optional[float] = None,
    max_gaussians: Optional[int] = None,
    linear_opacity: bool = False,
) -> GaussianScene:
    """Load standard 3DGS / 2DGS `.ply` files (Inria, gsplat, Nerfstudio, PostShot, 3DGS-DR, Ref-GS).

    Standard 3DGS `.ply` files containing `f_dc_0` and `scale_0` ALWAYS decode `opacity` via sigmoid
    unless `linear_opacity=True` is explicitly set. Camera & focus estimates are computed on the full
    scene BEFORE any `max_gaussians` subsampling so benchmarks remain camera-invariant across counts.
    """
    path = Path(ply_path)
    if not path.exists():
        raise FileNotFoundError(f"PLY file not found: {path}")

    plydata = PlyData.read(str(path))
    if "vertex" not in plydata:
        raise ValueError(f"PLY file {path} has no 'vertex' element")
    v = plydata["vertex"]
    prop_names = {p.name for p in v.properties}

    xyz = np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], axis=1).astype(np.float32)
    n_pts = xyz.shape[0]
    is_standard_3dgs = ("f_dc_0" in prop_names) and ("scale_0" in prop_names)

    # Opacity: standard 3DGS PLY ALWAYS stores logit opacity unless caller explicitly passes linear_opacity=True!
    if "opacity" in prop_names:
        op_raw = np.asarray(v["opacity"], dtype=np.float32)
        if linear_opacity or (not is_standard_3dgs and op_raw.min() >= 0.0 and op_raw.max() <= 1.0):
            op_lin = np.clip(op_raw, 0.0, 1.0)
        else:
            op_lin = 1.0 / (1.0 + np.exp(-np.clip(op_raw, -30.0, 30.0)))
    else:
        op_lin = np.full((n_pts,), 0.9, dtype=np.float32)

    # Spherical Harmonics (SH0..SH3; SH>=4 truncated cleanly to SH3 with warning!) or raw RGB
    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(prop_names):
        f_dc = np.stack(
            [np.asarray(v["f_dc_0"]), np.asarray(v["f_dc_1"]), np.asarray(v["f_dc_2"])],
            axis=1,
        ).astype(np.float32)[:, None, :]
        rest_names = sorted(
            [p.name for p in v.properties if p.name.startswith("f_rest_")],
            key=lambda s: int(s.split("_")[-1]),
        )
        if len(rest_names) >= 3 and len(rest_names) % 3 == 0:
            k_rest = len(rest_names) // 3
            deg_cand = int(round(math.sqrt(k_rest + 1) - 1))
            valid_k = (deg_cand + 1) ** 2 - 1
            if valid_k == k_rest:
                f_rest_flat = np.stack([np.asarray(v[nm], dtype=np.float32) for nm in rest_names], axis=1)
                f_rest = f_rest_flat.reshape(-1, 3, k_rest).transpose(0, 2, 1)  # [N, k_rest, 3]
                if deg_cand > 3:
                    warnings.warn(
                        f"PLY '{path.name}' contains SH degree {deg_cand} ({k_rest} rest bands); "
                        "truncating to SH degree 3 (15 rest bands) for CUDA SH evaluation.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    f_rest = f_rest[:, :15, :]
                    deg_cand = 3
                shs = np.concatenate([f_dc, f_rest], axis=1)
                sh_degree = deg_cand
            else:
                warnings.warn(
                    f"PLY '{path.name}' has non-square f_rest count ({len(rest_names)}); falling back to DC (SH0).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                shs = f_dc
                sh_degree = 0
        else:
            shs = f_dc
            sh_degree = 0
    elif {"red", "green", "blue"}.issubset(prop_names):
        rgb = np.stack([np.asarray(v["red"]), np.asarray(v["green"]), np.asarray(v["blue"])], axis=1).astype(np.float32)
        if rgb.max() > 1.5:
            rgb = rgb / 255.0
        shs = ((rgb - 0.5) / _C0)[:, None, :].astype(np.float32)
        sh_degree = 0
    else:
        shs = np.zeros((n_pts, 1, 3), dtype=np.float32)
        sh_degree = 0

    # Scales (3DGS scale_0..2, or 2DGS / Ref-GS / Ref-Gaussian scale_0..1 thin-surfel approximation)
    scale_names = sorted(
        [p.name for p in v.properties if p.name.startswith("scale_")],
        key=lambda s: int(s.split("_")[-1]),
    )
    if len(scale_names) >= 3:
        s_raw = np.stack([np.asarray(v[nm], dtype=np.float32) for nm in scale_names[:3]], axis=1)
        scales = np.exp(np.clip(s_raw, -20.0, 10.0)).astype(np.float32)
    elif len(scale_names) == 2:
        s2_raw = np.stack([np.asarray(v[nm], dtype=np.float32) for nm in scale_names[:2]], axis=1)
        s2_lin = np.exp(np.clip(s2_raw, -20.0, 10.0)).astype(np.float32)
        s_thin = np.maximum(np.minimum(s2_lin[:, 0], s2_lin[:, 1]) * 0.05, 1e-5)[:, None]
        scales = np.concatenate([s2_lin, s_thin], axis=1).astype(np.float32)
    else:
        extent = float(np.linalg.norm(np.percentile(xyz, 85, axis=0) - np.percentile(xyz, 15, axis=0)))
        s_def = max(extent * 0.004, 1e-4)
        scales = np.full((n_pts, 3), s_def, dtype=np.float32)

    # Rotations (normalized quaternions w, x, y, z)
    rot_names = sorted(
        [p.name for p in v.properties if p.name.startswith("rot_")],
        key=lambda s: int(s.split("_")[-1]),
    )
    if len(rot_names) >= 4:
        quats = np.stack([np.asarray(v[nm], dtype=np.float32) for nm in rot_names[:4]], axis=1)
        qnorm = np.linalg.norm(quats, axis=1, keepdims=True)
        bad = qnorm[:, 0] < 1e-8
        if np.any(bad):
            quats[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            qnorm[bad] = 1.0
        quats = (quats / qnorm).astype(np.float32)
    else:
        quats = np.zeros((n_pts, 4), dtype=np.float32)
        quats[:, 0] = 1.0

    # Sanitize NaN / Inf splats cleanly
    finite = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quats).all(axis=1)
        & np.isfinite(op_lin)
        & np.isfinite(shs[:, 0, :]).all(axis=1)
    )
    if not np.all(finite):
        xyz, scales, quats, op_lin, shs = xyz[finite], scales[finite], quats[finite], op_lin[finite], shs[finite]

    # Estimate camera, focus & scale on FULL scene BEFORE optional max_gaussians subsampling (invariant framing!)
    cams = discover_cameras(path)
    def_cam, ctr, rad, up_axis, focus_d, auto_s2mm, bmin, bmax = estimate_auto_camera_and_scale(
        xyz, op_lin, discovered_cams=cams, width=width, height=height
    )

    if max_gaussians is not None and xyz.shape[0] > max_gaussians:
        score = op_lin * np.prod(scales, axis=1) ** (1.0 / 3.0)
        keep = np.argpartition(score, -max_gaussians)[-max_gaussians:]
        xyz, scales, quats, op_lin, shs = xyz[keep], scales[keep], quats[keep], op_lin[keep], shs[keep]

    dev = torch.device(device)
    return GaussianScene(
        means=torch.from_numpy(np.ascontiguousarray(xyz)).to(dev),
        quats=torch.from_numpy(np.ascontiguousarray(quats)).to(dev),
        scales=torch.from_numpy(np.ascontiguousarray(scales)).to(dev),
        opacities=torch.from_numpy(np.ascontiguousarray(op_lin)).to(dev),
        shs=torch.from_numpy(np.ascontiguousarray(shs)).to(dev),
        sh_degree=int(sh_degree),
        is_linear_hdr=False,
        name=path.stem,
        source_path=str(path),
        scene_to_mm=float(scene_to_mm if scene_to_mm is not None else auto_s2mm),
        default_camera=def_cam,
        orbit_center=ctr,
        orbit_radius=rad,
        up_axis=up_axis,
        default_focus_depth=focus_d,
        bbox_min=bmin,
        bbox_max=bmax,
    )


def load_pt_scene(
    pt_path: str | Path,
    device: str | torch.device = "cuda",
    width: int = 1280,
    height: int = 720,
    scene_to_mm: Optional[float] = None,
    max_gaussians: Optional[int] = None,
    trust_checkpoint: bool = False,
) -> GaussianScene:
    """Load PyTorch 3DGS `.pt` checkpoints safely (`weights_only=True` by default).

    Set `trust_checkpoint=True` ONLY for locally generated trusted checkpoints containing custom objects.
    """
    path = Path(pt_path)
    if not path.exists():
        raise FileNotFoundError(f"PT checkpoint not found: {path}")

    ckpt = torch.load(str(path), map_location="cpu", weights_only=not trust_checkpoint)
    if isinstance(ckpt, dict) and "splats" in ckpt and isinstance(ckpt["splats"], dict):
        d = ckpt["splats"]
        is_raw_gsplat = True
    elif isinstance(ckpt, dict):
        d = ckpt
        is_raw_gsplat = False
    else:
        raise ValueError(f"Unsupported .pt structure in {path}: {type(ckpt)}")

    means = d["means"].detach().float()
    quats = d["quats"].detach().float()
    quats = quats / torch.linalg.norm(quats, dim=-1, keepdim=True).clamp_min(1e-8)

    scales = d["scales"].detach().float()
    opacities = d["opacities"].detach().float().reshape(-1)
    if is_raw_gsplat or (scales.min().item() < 0.0):
        scales = torch.exp(scales.clamp(-20.0, 10.0))
    if is_raw_gsplat or (opacities.min().item() < 0.0 or opacities.max().item() > 1.0):
        opacities = torch.sigmoid(opacities)

    if "shs" in d:
        shs = d["shs"].detach().float()
        sh_degree = int(d.get("sh_degree", round(math.sqrt(shs.shape[1]) - 1)))
        if sh_degree > 3 and shs.shape[1] > 16:
            warnings.warn(f"Checkpoint '{path.name}' SH degree {sh_degree} truncated to SH3.", RuntimeWarning, stacklevel=2)
            shs = shs[:, :16, :]
            sh_degree = 3
    elif "sh0" in d:
        sh0 = d["sh0"].detach().float()
        if "shN" in d and d["shN"] is not None:
            shs = torch.cat([sh0, d["shN"].detach().float()], dim=1)
        else:
            shs = sh0
        sh_degree = int(round(math.sqrt(shs.shape[1]) - 1))
        if sh_degree > 3 and shs.shape[1] > 16:
            shs = shs[:, :16, :]
            sh_degree = 3
    else:
        raise ValueError(f"Checkpoint {path} missing 'shs' or 'sh0'")

    is_hdr = bool(
        str(d.get("mode", "")).lower() == "hdr"
        or "hdr" in path.stem.lower()
        or bool(d.get("is_linear_hdr", False))
    )

    # Estimate camera, focus & scale BEFORE optional max_gaussians subsampling (invariant framing!)
    xyz_np = means.numpy()
    op_np = opacities.numpy()
    cams = discover_cameras(path)
    def_cam, ctr, rad, up_axis, focus_d, auto_s2mm, bmin, bmax = estimate_auto_camera_and_scale(
        xyz_np, op_np, discovered_cams=cams, width=width, height=height
    )

    if max_gaussians is not None and means.shape[0] > max_gaussians:
        score = opacities * scales.prod(dim=-1).pow(1.0 / 3.0)
        keep = torch.topk(score, k=max_gaussians, sorted=False).indices
        means, quats, scales, opacities, shs = means[keep], quats[keep], scales[keep], opacities[keep], shs[keep]

    dev = torch.device(device)
    scene_name = path.parent.name if path.stem in ("splats_hdr", "splats_ldr", "point_cloud") else path.stem
    return GaussianScene(
        means=means.to(dev).contiguous(),
        quats=quats.to(dev).contiguous(),
        scales=scales.to(dev).contiguous(),
        opacities=opacities.to(dev).contiguous(),
        shs=shs.to(dev).contiguous(),
        sh_degree=sh_degree,
        is_linear_hdr=is_hdr,
        name=scene_name,
        source_path=str(path),
        scene_to_mm=float(scene_to_mm if scene_to_mm is not None else auto_s2mm),
        default_camera=def_cam,
        orbit_center=ctr,
        orbit_radius=rad,
        up_axis=up_axis,
        default_focus_depth=focus_d,
        bbox_min=bmin,
        bbox_max=bmax,
    )


def load_scene(
    path: str | Path,
    device: str | torch.device = "cuda",
    width: int = 1280,
    height: int = 720,
    scene_to_mm: Optional[float] = None,
    max_gaussians: Optional[int] = None,
    linear_opacity: bool = False,
    trust_checkpoint: bool = False,
) -> GaussianScene:
    """Scene loader entrypoint: dispatches `.ply` and safe `.pt`/`.pth` checkpoints."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".ply":
        return load_ply_scene(
            p,
            device=device,
            width=width,
            height=height,
            scene_to_mm=scene_to_mm,
            max_gaussians=max_gaussians,
            linear_opacity=linear_opacity,
        )
    if ext in (".pt", ".pth", ".ckpt"):
        return load_pt_scene(
            p,
            device=device,
            width=width,
            height=height,
            scene_to_mm=scene_to_mm,
            max_gaussians=max_gaussians,
            trust_checkpoint=trust_checkpoint,
        )
    raise ValueError(f"Unsupported scene file extension '{ext}' for {p}. Expected .ply or .pt")
