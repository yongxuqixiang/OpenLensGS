"""Fast GPU Pinhole 3DGS renderer & 2.5D RGB+D Depth-Blur post-process baseline.

Used for:
  1. Studio 3-way interactive split curtain (`Pinhole 3DGS` | `2.5D Depth-Blur` | `OpenLensGS True 3D`)
  2. Click-to-Focus 3D depth probing (`probe_depth`, 384px pinhole depth map + 5x5 median patch)
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from ..cuda._gsplat_import import (
    import_gsplat_wrapper,
    isect_tiles_compat,
    project_gaussians_packed,
)
from ..cuda.ops import get_ops_ext
from ..types import Camera, GaussianScene


def aces_filmic(x: torch.Tensor, exposure: float = 1.0) -> torch.Tensor:
    y = (x * exposure).clamp_min(0.0)
    mapped = ((y * (2.51 * y + 0.03)) / (y * (2.43 * y + 0.59) + 0.14)).clamp(0.0, 1.0)
    return torch.pow(mapped.clamp_min(1e-7), 1.0 / 2.2)


def reinhard_tonemap(x: torch.Tensor, exposure: float = 1.0) -> torch.Tensor:
    y = (x * exposure).clamp_min(0.0)
    mapped = y / (1.0 + y)
    return torch.pow(mapped.clamp_min(1e-7), 1.0 / 2.2)


def apply_tonemap(rgb: torch.Tensor, linear_hdr: bool, tonemap: str, exposure: float) -> torch.Tensor:
    if not linear_hdr:
        return (rgb * exposure).clamp(0.0, 1.0)
    if tonemap == "aces":
        return aces_filmic(rgb, exposure=exposure)
    if tonemap == "reinhard":
        return reinhard_tonemap(rgb, exposure=exposure)
    return rgb * exposure


@torch.no_grad()
def render_pinhole_rgbd(
    scene: GaussianScene,
    cam: Camera,
    focal_mm: Optional[float] = None,
    sensor_w_mm: float = 36.0,
    linear_hdr: Optional[bool] = None,
    return_depth: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Render standard Pinhole 3DGS RGB [H, W, 3] (and optional expected depth [H, W]) via gsplat."""
    gsplat_w = import_gsplat_wrapper()
    ops = get_ops_ext()
    dev = scene.device
    H, W = cam.height, cam.width
    use_hdr = scene.is_linear_hdr if linear_hdr is None else bool(linear_hdr)

    if focal_mm is not None:
        f_px = float(W) * (float(focal_mm) / float(sensor_w_mm))
        K = torch.tensor(
            [[f_px, 0.0, 0.5 * W], [0.0, f_px, 0.5 * H], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=dev,
        )
    else:
        K = cam.K(1.0, device=dev)

    viewmat = cam.viewmat(device=dev)[None]
    g_ids, radii, means2d, depths, conics = project_gaussians_packed(
        gsplat_w,
        scene.means,
        scene.quats,
        scene.scales,
        scene.opacities,
        viewmat,
        K[None],
        W,
        H,
        eps2d=0.3,
        near_plane=0.05,
        far_plane=1e10,
        radius_clip=0.0,
    )
    if g_ids.numel() == 0:
        empty_rgb = torch.zeros((H, W, 3), dtype=torch.float32, device=dev)
        empty_d = torch.full((H, W), float(scene.default_focus_depth), dtype=torch.float32, device=dev)
        return empty_rgb, (empty_d if return_depth else None)

    vm_np = cam.world_to_cam
    cam_off = vm_np[:3, :3].T @ vm_np[:3, 3]
    clamp_max = 65000.0 if use_hdr else 1.0
    colors = ops.eval_sh_packed_cuda(
        scene.means,
        scene.shs,
        g_ids,
        float(cam_off[0]),
        float(cam_off[1]),
        float(cam_off[2]),
        float(clamp_max),
        int(scene.sh_degree),
    )
    opacities = scene.opacities[g_ids]

    tile_size = 16
    tile_w = (W + tile_size - 1) // tile_size
    tile_h = (H + tile_size - 1) // tile_size
    img_ids = torch.zeros((g_ids.numel(),), dtype=torch.int64, device=dev)
    packed_idx = torch.arange(g_ids.numel(), dtype=torch.int64, device=dev)
    _, isect_ids, flatten_ids = isect_tiles_compat(
        gsplat_w,
        means2d,
        radii,
        depths,
        tile_size,
        tile_w,
        tile_h,
        n_images=1,
        image_ids=img_ids,
        gaussian_ids=packed_idx,
        conics=conics,
        opacities=opacities,
    )
    isect_offsets = gsplat_w.isect_offset_encode(isect_ids, 1, tile_w, tile_h)

    if return_depth:
        feat = torch.cat([colors, depths[:, None]], dim=-1).contiguous()
        out, alpha = gsplat_w.rasterize_to_pixels(
            means2d, conics, feat, opacities, W, H, tile_size, isect_offsets, flatten_ids, packed=True
        )
        rgb = out[0, :, :, :3]
        depth_exp = out[0, :, :, 3] / alpha[0, :, :, 0].clamp_min(1e-3)
        depth_exp = torch.where(alpha[0, :, :, 0] > 0.05, depth_exp, torch.full_like(depth_exp, 1e4))
        return rgb, depth_exp
    else:
        out, _ = gsplat_w.rasterize_to_pixels(
            means2d, conics, colors, opacities, W, H, tile_size, isect_offsets, flatten_ids, packed=True
        )
        return out[0], None


_DISK_OFFSET_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def _get_disk_offsets(n_taps: int, device: torch.device) -> torch.Tensor:
    key = (n_taps, str(device))
    if key not in _DISK_OFFSET_CACHE:
        idx = torch.arange(n_taps, dtype=torch.float32, device=device) + 0.5
        r = torch.sqrt(idx / float(n_taps))
        ang = idx * (math.pi * (3.0 - math.sqrt(5.0)))
        _DISK_OFFSET_CACHE[key] = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], dim=-1).contiguous()
    return _DISK_OFFSET_CACHE[key]


@torch.no_grad()
def render_25d_depth_blur(
    scene: GaussianScene,
    cam: Camera,
    efl_mm: float = 50.0,
    f_number: float = 1.8,
    focus_depth: float = 3.0,
    scene_to_mm: float = 1000.0,
    sensor_w_mm: float = 36.0,
    linear_hdr: Optional[bool] = None,
    tonemap: str = "aces",
    exposure: float = 1.0,
    n_taps: int = 64,
    max_radius_px: float = 96.0,
) -> torch.Tensor:
    """Fair 64-tap / 96px-cap 2.5D RGB+D post-process depth-blur baseline (gather on single-layer pinhole RGB+D).

    Matches OpenLensGS's high sample count (`n_taps=64`) and large blur radius (`max_radius_px=96`) while
    faithfully representing the fundamental limitation of single-layer post-process DoF: because the pinhole
    RGB+D image contains no disoccluded background radiance behind foreground edges, foreground defocus must
    either bleed over or hard-clip against the single-layer depth map.
    """
    use_hdr = scene.is_linear_hdr if linear_hdr is None else bool(linear_hdr)
    rgb_pin, depth = render_pinhole_rgbd(
        scene, cam, focal_mm=efl_mm, sensor_w_mm=sensor_w_mm, linear_hdr=use_hdr, return_depth=True
    )
    assert depth is not None
    dev = rgb_pin.device
    H, W = rgb_pin.shape[:2]

    f_px = float(W) * (float(efl_mm) / float(sensor_w_mm))
    A_mm = float(efl_mm) / (2.0 * max(float(f_number), 0.5))
    coc_scale = f_px * (A_mm / max(float(scene_to_mm), 1e-3))
    inv_zf = 1.0 / max(float(focus_depth), 1e-3)

    coc_px = (coc_scale * (inv_zf - 1.0 / depth.clamp_min(0.05))).clamp(-max_radius_px, max_radius_px)
    abs_coc = coc_px.abs()

    offsets = _get_disk_offsets(n_taps, dev)  # [T, 2]
    src = torch.cat([rgb_pin, coc_px.unsqueeze(-1), depth.unsqueeze(-1)], dim=-1).permute(2, 0, 1).unsqueeze(0)

    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=dev) + 0.5,
        torch.arange(W, dtype=torch.float32, device=dev) + 0.5,
        indexing="ij",
    )
    inv_w = 2.0 / float(W)
    inv_h = 2.0 / float(H)

    # Multi-scale tile max-CoC dilation (16px tile + 3x3 neighborhood) so large foreground blurs gather cleanly up to 96px!
    tile_max = F.max_pool2d(abs_coc[None, None], kernel_size=16, stride=16, ceil_mode=True)
    tile_dil = F.max_pool2d(tile_max, kernel_size=5, stride=1, padding=2)
    rad_map = F.interpolate(tile_dil, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    rad_map = torch.maximum(rad_map, abs_coc).clamp(0.0, max_radius_px)

    acc_rgb = torch.zeros((3, H, W), dtype=torch.float32, device=dev)
    acc_w = torch.zeros((1, H, W), dtype=torch.float32, device=dev)

    center_d = depth.unsqueeze(0)  # [1, H, W]
    for t in range(n_taps):
        ox = offsets[t, 0] * rad_map
        oy = offsets[t, 1] * rad_map
        dist = torch.hypot(ox, oy)
        gx = (xx + ox) * inv_w - 1.0
        gy = (yy + oy) * inv_h - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        samp = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
        s_rgb = samp[:3]
        s_coc = samp[3:4].abs()
        s_depth = samp[4:5]

        # Soft scatter-as-gather transition (smooth 1.5px ramp reduces hard step aliasing cleanly)
        fg_reach = ((s_depth < center_d).float()) * ((s_coc - dist.unsqueeze(0) + 1.0) / 1.5).clamp(0.0, 1.0)
        bg_cov = ((abs_coc.unsqueeze(0) - dist.unsqueeze(0) + 1.0) / 1.5).clamp(0.0, 1.0)
        bg_reach = ((s_depth >= center_d).float()) * bg_cov * ((s_coc - dist.unsqueeze(0) + 1.5) / 1.5).clamp(0.0, 1.0)
        w = torch.maximum(fg_reach, bg_reach) / (s_coc.clamp_min(1.0) ** 2)
        acc_rgb = acc_rgb + s_rgb * w
        acc_w = acc_w + w

    fallback = rgb_pin.permute(2, 0, 1)
    out_lin = torch.where(acc_w > 1e-6, acc_rgb / acc_w.clamp_min(1e-6), fallback).permute(1, 2, 0)
    return apply_tonemap(out_lin, linear_hdr=use_hdr, tonemap=tonemap, exposure=exposure)
