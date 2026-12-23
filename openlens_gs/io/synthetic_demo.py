"""Built-in self-contained procedural 3DGS optical test bench & demo scene generator.

Requires ZERO external downloads or local datasets. Produces a rich 3D multi-depth scene with:
  - Near foreground occlusion pillars (z ~ 1.35 m) to test 3D multi-aperture partial occlusion vs 2.5D halos
  - Sharp midground sculptural centerpiece (z ~ 2.40 m, default focus plane)
  - Textured backdrop wall + bright HDR/LDR specular bokeh light orbs (z ~ 4.2-6.2 m) showcasing
    Petzval swirl, Trioplan soap-bubble rings, Cooke 2x vertical ovals, and polygonal iris bokeh!
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from ..types import Camera, GaussianScene

_C0 = 0.28209479177387814


def _generate_procedural_arrays(
    num_gaussians: int = 16000,
    seed: int = 42,
    linear_hdr: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic (xyz, scales, quats, opacities_lin, rgb_colors) arrays."""
    rng = np.random.default_rng(int(seed))
    n_total = max(int(num_gaussians), 1024)

    n_fg = int(n_total * 0.16)      # Foreground occlusion bars (left/right edges)
    n_subj = int(n_total * 0.44)    # Midground hero torus-knot + pedestal (z ~ 2.4m)
    n_wall = int(n_total * 0.30)    # Background studio wall + floor grid (z ~ 4.4m)
    n_orbs = n_total - n_fg - n_subj - n_wall  # Distant glowing bokeh light orbs (z ~ 4.8-6.4m)

    xyz_list, sc_list, op_list, rgb_list = [], [], [], []

    # 1. Foreground occlusion bars (z = 1.35 m) — strong near-field defocus + occlusion edge!
    fg_side = rng.choice([-1.0, 1.0], size=n_fg)
    fg_x = fg_side * rng.uniform(0.32, 0.56, size=n_fg)
    fg_y = rng.uniform(-0.65, 0.65, size=n_fg)
    fg_z = rng.normal(1.35, 0.03, size=n_fg)
    xyz_list.append(np.stack([fg_x, fg_y, fg_z], axis=1))
    sc_list.append(np.full((n_fg, 3), 0.022, dtype=np.float32))
    op_list.append(np.full((n_fg,), 0.94, dtype=np.float32))
    # Deep forest/slate foreground bars with subtle vertical stripe variation
    stripe = 0.5 + 0.5 * np.sin(fg_y * 18.0)
    fg_rgb = np.stack([
        0.10 + 0.10 * stripe,
        0.24 + 0.18 * stripe,
        0.22 + 0.12 * (1.0 - stripe),
    ], axis=1)
    rgb_list.append(fg_rgb)

    # 2. Midground sharp hero subject (z = 2.40 m): colorful sculptural trefoil torus + fine rings
    t = rng.uniform(0.0, 2.0 * math.pi, size=n_subj)
    u = rng.uniform(0.0, 2.0 * math.pi, size=n_subj)
    r_tube = 0.13 + 0.03 * np.sin(6.0 * t)
    cx = (0.38 + 0.15 * np.cos(3.0 * t)) * np.cos(2.0 * t)
    cy = (0.38 + 0.15 * np.cos(3.0 * t)) * np.sin(2.0 * t)
    cz = 0.18 * np.sin(3.0 * t)
    sx = cx + r_tube * np.cos(u) * np.cos(2.0 * t) + rng.normal(0.0, 0.006, size=n_subj)
    sy = cy + r_tube * np.cos(u) * np.sin(2.0 * t) + rng.normal(0.0, 0.006, size=n_subj)
    sz = 2.40 + cz + r_tube * np.sin(u) + rng.normal(0.0, 0.006, size=n_subj)
    xyz_list.append(np.stack([sx, sy, sz], axis=1))
    sc_list.append(np.full((n_subj, 3), 0.015, dtype=np.float32))
    op_list.append(np.full((n_subj,), 0.95, dtype=np.float32))
    # Rich iridescent gold / coral / teal sculptural coloring
    hue_a = 0.5 + 0.5 * np.cos(2.0 * t)
    hue_b = 0.5 + 0.5 * np.sin(3.0 * t + 0.8)
    s_rgb = np.stack([
        0.25 + 0.65 * hue_a,
        0.30 + 0.50 * hue_b,
        0.20 + 0.65 * (1.0 - hue_a),
    ], axis=1)
    rgb_list.append(s_rgb)

    # 3. Background studio wall (z = 4.6 m): warm charcoal architectural wall with subtle checker texture
    wx = rng.uniform(-2.8, 2.8, size=n_wall)
    wy = rng.uniform(-1.8, 1.8, size=n_wall)
    wz = rng.normal(4.60, 0.04, size=n_wall)
    xyz_list.append(np.stack([wx, wy, wz], axis=1))
    sc_list.append(np.full((n_wall, 3), 0.055, dtype=np.float32))
    op_list.append(np.full((n_wall,), 0.92, dtype=np.float32))
    chk = ((np.floor(wx * 2.5) + np.floor(wy * 2.5)) % 2.0) * 0.08
    w_rgb = np.stack([
        0.09 + chk,
        0.10 + chk * 1.1,
        0.13 + chk * 1.3,
    ], axis=1)
    rgb_list.append(w_rgb)

    # 4. Distant glowing bokeh point-light orbs (z = 4.5 - 6.0 m) for dramatic optical bokeh discs!
    n_clusters = 36
    cluster_x = rng.uniform(-2.2, 2.2, size=n_clusters)
    cluster_y = rng.uniform(-1.3, 1.3, size=n_clusters)
    cluster_z = rng.uniform(4.5, 6.0, size=n_clusters)
    palette = np.array([
        [1.0, 0.78, 0.30],  # warm tungsten gold
        [0.25, 0.85, 1.0],  # cinema cyan
        [1.0, 0.35, 0.65],  # neon magenta
        [0.95, 0.98, 1.0],  # cool specular white
        [1.0, 0.52, 0.18],  # amber lantern
    ], dtype=np.float32)
    cluster_col = palette[rng.integers(0, len(palette), size=n_clusters)]
    gain = 6.5 if linear_hdr else 1.0

    cid = rng.integers(0, n_clusters, size=n_orbs)
    ox = cluster_x[cid] + rng.normal(0.0, 0.025, size=n_orbs)
    oy = cluster_y[cid] + rng.normal(0.0, 0.025, size=n_orbs)
    oz = cluster_z[cid] + rng.normal(0.0, 0.025, size=n_orbs)
    xyz_list.append(np.stack([ox, oy, oz], axis=1))
    sc_list.append(np.full((n_orbs, 3), 0.026, dtype=np.float32))
    op_list.append(np.full((n_orbs,), 0.98, dtype=np.float32))
    rgb_list.append(cluster_col[cid] * gain)

    xyz = np.concatenate(xyz_list, axis=0).astype(np.float32)
    scales = np.concatenate(sc_list, axis=0).astype(np.float32)
    opacities = np.concatenate(op_list, axis=0).astype(np.float32)
    rgb = np.concatenate(rgb_list, axis=0).astype(np.float32)
    quats = np.zeros((xyz.shape[0], 4), dtype=np.float32)
    quats[:, 0] = 1.0
    return xyz, scales, quats, opacities, rgb


def create_synthetic_demo_scene(
    num_gaussians: int = 16000,
    seed: int = 42,
    device: str | torch.device = "cuda",
    width: int = 1280,
    height: int = 720,
    linear_hdr: bool = True,
) -> GaussianScene:
    """Create a self-contained procedural 3DGS optical test bench directly in memory."""
    xyz, scales, quats, op_lin, rgb = _generate_procedural_arrays(
        num_gaussians=num_gaussians, seed=seed, linear_hdr=linear_hdr
    )
    sh0 = ((rgb - 0.5) / _C0)[:, None, :].astype(np.float32)

    cam = Camera.look_at(
        eye=(0.0, 0.0, 0.0),
        target=(0.0, 0.0, 2.40),
        up=(0.0, -1.0, 0.0),
        width=width,
        height=height,
        focal_mm=50.0,
        name="synthetic_optical_bench",
    )
    dev = torch.device(device)
    return GaussianScene(
        means=torch.from_numpy(np.ascontiguousarray(xyz)).to(dev),
        quats=torch.from_numpy(np.ascontiguousarray(quats)).to(dev),
        scales=torch.from_numpy(np.ascontiguousarray(scales)).to(dev),
        opacities=torch.from_numpy(np.ascontiguousarray(op_lin)).to(dev),
        shs=torch.from_numpy(np.ascontiguousarray(sh0)).to(dev),
        sh_degree=0,
        is_linear_hdr=bool(linear_hdr),
        name="synthetic_optical_bench",
        source_path="builtin://synthetic_optical_bench",
        scene_to_mm=1000.0,
        default_camera=cam,
        orbit_center=np.array([0.0, 0.0, 2.40], dtype=np.float32),
        orbit_radius=2.40,
        up_axis=np.array([0.0, -1.0, 0.0], dtype=np.float32),
        default_focus_depth=2.40,
        bbox_min=xyz.min(axis=0),
        bbox_max=xyz.max(axis=0),
    )


def write_synthetic_demo_ply(
    out_path: str | Path,
    num_gaussians: int = 12000,
    seed: int = 42,
    sh_degree: int = 1,
    include_scale_z: bool = True,
) -> Path:
    """Write a standard binary 3DGS (or 2DGS if `include_scale_z=False`) `.ply` file for offline tests & demos."""
    xyz, scales, quats, op_lin, rgb = _generate_procedural_arrays(
        num_gaussians=num_gaussians, seed=seed, linear_hdr=False
    )
    n = xyz.shape[0]
    f_dc = ((rgb.clip(0.0, 1.0) - 0.5) / _C0).astype(np.float32)
    op_logit = np.log(np.clip(op_lin, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(op_lin, 1e-4, 1.0 - 1e-4))).astype(np.float32)
    log_scales = np.log(np.clip(scales, 1e-6, 100.0)).astype(np.float32)

    k_rest = max(0, ((sh_degree + 1) ** 2 - 1) * 3)
    dtype_fields = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
    ]
    for i in range(k_rest):
        dtype_fields.append((f"f_rest_{i}", "f4"))
    dtype_fields.append(("opacity", "f4"))
    dtype_fields.extend([("scale_0", "f4"), ("scale_1", "f4")])
    if include_scale_z:
        dtype_fields.append(("scale_2", "f4"))
    dtype_fields.extend([("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4")])

    arr = np.zeros(n, dtype=dtype_fields)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    arr["opacity"] = op_logit
    arr["scale_0"], arr["scale_1"] = log_scales[:, 0], log_scales[:, 1]
    if include_scale_z:
        arr["scale_2"] = log_scales[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(p))
    return p
