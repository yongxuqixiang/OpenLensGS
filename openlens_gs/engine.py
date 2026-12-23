"""High-level OpenLensGS accelerated rendering engine (FastPolyLens-v3)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .baselines.depth_blur_25d import apply_tonemap, render_25d_depth_blur, render_pinhole_rgbd
from .cuda._gsplat_import import (
    import_gsplat_wrapper,
    isect_tiles_compat,
    project_gaussians_packed,
)
from .cuda.fast_polylens_cuda import FastPolyLensWorkspace, get_fast_polylens_ext
from .cuda.ops import get_ops_ext
from .io.scene_loader import load_scene
from .lenses.polylens_model import PolyLensProfile
from .lenses.presets import LensMetadata, get_lens, list_lenses, render_lens_psf_preview
from .types import Camera, GaussianScene, RenderConfig, RenderResult

MAX_CUDA_SLABS = 32
MAX_CUDA_SAMPLES = 128


def recommend_tier(device: str | torch.device = "cuda") -> str:
    """Auto-select safe default hardware tier: 'eco' for <=10GB GPUs, 'balanced' for >10GB GPUs."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return "eco"
    props = torch.cuda.get_device_properties(dev)
    vram_gb = float(props.total_memory) / (1024.0 ** 3)
    return "eco" if vram_gb < 10.5 else "balanced"


def _apply_anamorphic_blue_flare(rgb_lin: torch.Tensor, strength: float, is_hdr: bool) -> torch.Tensor:
    """Fast GPU-only horizontal cyan/blue streak flare on bright specular highlights (zero CPU sync)."""
    if strength <= 0.0:
        return rgb_lin
    luma = 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]
    thresh = 1.8 if is_hdr else 0.85
    peaks = (luma - thresh).clamp_min(0.0).clamp_max(8.0)
    H, W = peaks.shape
    p_in = peaks[None, None]
    w_q = max(16, W // 4)
    h_q = max(16, H // 2)
    p_s = F.interpolate(p_in, size=(h_q, w_q), mode="area")
    k1 = max(9, (w_q // 6) | 1)
    k2 = max(17, (w_q // 3) | 1)
    s1 = F.avg_pool2d(p_s, kernel_size=(1, k1), stride=1, padding=(0, k1 // 2))
    s2 = F.avg_pool2d(p_s, kernel_size=(1, k2), stride=1, padding=(0, k2 // 2))
    streak = F.interpolate(0.65 * s1 + 0.35 * s2, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    tint = torch.tensor([0.18, 0.52, 1.0], dtype=rgb_lin.dtype, device=rgb_lin.device)
    return rgb_lin + (strength * 0.45) * streak.unsqueeze(-1) * tint[None, None, :]


def _format_output_tensor(img_f32: torch.Tensor, output_dtype: str) -> torch.Tensor:
    if output_dtype == "uint8":
        return (img_f32.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)
    if output_dtype == "float16":
        return img_f32.to(torch.float16)
    return img_f32


class OpenLensEngine:
    """Real-time accelerated multi-element physical camera lens engine for 3DGS."""

    def __init__(self, device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        self.workspace = FastPolyLensWorkspace(self.device)
        self.scene: Optional[GaussianScene] = None
        self._lenses: Dict[str, PolyLensProfile] = {}
        self._last_slab_key: Optional[Tuple] = None
        self._last_slab_meta: Optional[Dict] = None
        self._gsplat_w = None
        self._ops = None
        self._fast_ext = None

    def _ensure_backends(self) -> None:
        if self._gsplat_w is None:
            self._gsplat_w = import_gsplat_wrapper()
        if self._ops is None:
            self._ops = get_ops_ext()
        if self._fast_ext is None:
            self._fast_ext = get_fast_polylens_ext()

    def load_scene(
        self,
        path: str | Path,
        width: int = 1280,
        height: int = 720,
        scene_to_mm: Optional[float] = None,
        max_gaussians: Optional[int] = None,
        linear_opacity: bool = False,
        trust_checkpoint: bool = False,
    ) -> GaussianScene:
        scene = load_scene(
            path,
            device=self.device,
            width=width,
            height=height,
            scene_to_mm=scene_to_mm,
            max_gaussians=max_gaussians,
            linear_opacity=linear_opacity,
            trust_checkpoint=trust_checkpoint,
        )
        self.set_scene(scene)
        return scene

    def set_scene(self, scene: GaussianScene) -> None:
        self.scene = scene.to(self.device) if scene.device != self.device else scene
        self._last_slab_key = None
        self._last_slab_meta = None

    def get_lens(self, lens_id: str) -> PolyLensProfile:
        if lens_id not in self._lenses:
            self._lenses[lens_id] = get_lens(lens_id, device=self.device)
        return self._lenses[lens_id]

    @staticmethod
    def list_lenses() -> List[LensMetadata]:
        return list_lenses()

    @staticmethod
    def recommend_tier(device: str | torch.device = "cuda") -> str:
        return recommend_tier(device)

    @torch.no_grad()
    def render_psf(
        self,
        lens_id: str,
        rho: float = 0.80,
        f_number: Optional[float] = None,
        iris_blades: int = 0,
        iris_rotation_deg: float = 0.0,
        defocus_diopters: float = 0.35,
        size: int = 128,
    ) -> torch.Tensor:
        lens = self.get_lens(lens_id)
        return render_lens_psf_preview(
            lens,
            rho=rho,
            f_number=f_number,
            iris_blades=iris_blades,
            iris_rotation_deg=iris_rotation_deg,
            defocus_diopters=defocus_diopters,
            size=size,
        )

    @torch.no_grad()
    def probe_depth(
        self,
        cam: Camera,
        u_norm: float,
        v_norm: float,
        focal_mm: Optional[float] = None,
        sensor_w_mm: float = 36.0,
        scene: Optional[GaussianScene] = None,
    ) -> float:
        """Click-to-Focus 3D depth probe (384px pinhole expected-depth map + 5x5 median patch)."""
        sc = scene if scene is not None else self.scene
        if sc is None:
            raise RuntimeError("No scene loaded in OpenLensEngine")
        scale = min(1.0, 384.0 / max(float(cam.width), float(cam.height)))
        pw = max(64, int(round(cam.width * scale)))
        ph = max(64, int(round(cam.height * scale)))
        pcam = cam.resized(pw, ph)
        _, depth_map = render_pinhole_rgbd(
            sc, pcam, focal_mm=focal_mm, sensor_w_mm=sensor_w_mm, return_depth=True
        )
        assert depth_map is not None
        px = int(max(0, min(pw - 1, round(float(u_norm) * (pw - 1)))))
        py = int(max(0, min(ph - 1, round(float(v_norm) * (ph - 1)))))
        x0, x1 = max(0, px - 2), min(pw, px + 3)
        y0, y1 = max(0, py - 2), min(ph, py + 3)
        patch = depth_map[y0:y1, x0:x1]
        valid = patch[patch < 5e3]
        if valid.numel() == 0:
            return float(sc.default_focus_depth)
        return float(torch.median(valid).item())

    @torch.no_grad()
    def render_pinhole(
        self,
        cam: Camera,
        cfg: Optional[RenderConfig] = None,
        scene: Optional[GaussianScene] = None,
    ) -> RenderResult:
        sc = scene if scene is not None else self.scene
        if sc is None:
            raise RuntimeError("No scene loaded in OpenLensEngine")
        c = cfg or RenderConfig()
        lens = self.get_lens(c.lens_id)
        eff_efl = float(c.focal_mm if c.focal_mm is not None else lens.efl_mm)
        use_hdr = sc.is_linear_hdr if c.linear_hdr is None else bool(c.linear_hdr)

        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        rgb_lin, _ = render_pinhole_rgbd(
            sc, cam, focal_mm=eff_efl, sensor_w_mm=c.sensor_w_mm, linear_hdr=use_hdr, return_depth=False
        )
        img = apply_tonemap(rgb_lin, linear_hdr=use_hdr, tonemap=c.tonemap, exposure=c.exposure)
        out = _format_output_tensor(img, c.output_dtype)
        t1.record()
        torch.cuda.synchronize(self.device)
        ms = float(t0.elapsed_time(t1))
        return RenderResult(
            image=out,
            linear_hdr=rgb_lin if c.tonemap == "none" else None,
            stats={
                "cuda_ms": ms,
                "fps": 1000.0 / max(ms, 1e-4),
                "active_vram_mb": float(torch.cuda.memory_allocated(self.device)) / (1024.0 ** 2),
                "num_gaussians": float(sc.num_gaussians),
                "spp": 1.0,
                "focal_mm": eff_efl,
            },
        )

    @torch.no_grad()
    def render_25d_baseline(
        self,
        cam: Camera,
        cfg: Optional[RenderConfig] = None,
        scene: Optional[GaussianScene] = None,
    ) -> RenderResult:
        sc = scene if scene is not None else self.scene
        if sc is None:
            raise RuntimeError("No scene loaded in OpenLensEngine")
        c = cfg or RenderConfig()
        lens = self.get_lens(c.lens_id)
        eff_efl = float(c.focal_mm if c.focal_mm is not None else lens.efl_mm)
        eff_fnum = float(c.f_number if c.f_number is not None else lens.f_number_native)
        focus_d = float(c.focus_depth if c.focus_depth is not None else sc.default_focus_depth)
        s2mm = float(c.scene_to_mm if c.scene_to_mm is not None else sc.scene_to_mm)
        use_hdr = sc.is_linear_hdr if c.linear_hdr is None else bool(c.linear_hdr)

        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        img = render_25d_depth_blur(
            sc,
            cam,
            efl_mm=eff_efl,
            f_number=eff_fnum,
            focus_depth=focus_d,
            scene_to_mm=s2mm,
            sensor_w_mm=c.sensor_w_mm,
            linear_hdr=use_hdr,
            tonemap=c.tonemap,
            exposure=c.exposure,
        )
        out = _format_output_tensor(img, c.output_dtype)
        t1.record()
        torch.cuda.synchronize(self.device)
        ms = float(t0.elapsed_time(t1))
        return RenderResult(
            image=out,
            stats={
                "cuda_ms": ms,
                "fps": 1000.0 / max(ms, 1e-4),
                "active_vram_mb": float(torch.cuda.memory_allocated(self.device)) / (1024.0 ** 2),
                "num_gaussians": float(sc.num_gaussians),
                "spp": 64.0,
                "focal_mm": eff_efl,
                "f_number": eff_fnum,
                "focus_depth": focus_d,
            },
        )

    @torch.no_grad()
    def render(
        self,
        cam: Camera,
        cfg: Optional[RenderConfig] = None,
        *,
        scene: Optional[GaussianScene] = None,
        profile: bool = False,
        reuse_slabs: bool = False,
        return_linear: bool = False,
    ) -> RenderResult:
        """Render one frame using FastPolyLens-v3 accelerated CUDA pipeline."""
        self._ensure_backends()
        sc = scene if scene is not None else self.scene
        if sc is None:
            raise RuntimeError("No scene loaded in OpenLensEngine")
        c = cfg or RenderConfig()
        tier = c.resolved_tier()

        # Start outer CUDA timer BEFORE optical parameter export & LUT lookup for fair E2E timing!
        ev_outer_start = ev_start = ev_proj = ev_rast = ev_mip = ev_int = None
        if profile:
            ev_outer_start = torch.cuda.Event(enable_timing=True)
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_proj = torch.cuda.Event(enable_timing=True)
            ev_rast = torch.cuda.Event(enable_timing=True)
            ev_mip = torch.cuda.Event(enable_timing=True)
            ev_int = torch.cuda.Event(enable_timing=True)
            ev_outer_start.record()

        lens = self.get_lens(c.lens_id)
        L = int(c.num_slabs if c.num_slabs is not None else tier.num_slabs)
        half_res = bool(tier.half_res_defocus if c.half_res_defocus is None else c.half_res_defocus)
        L_hi = int(c.num_hi_slabs if c.num_hi_slabs is not None else (tier.num_hi_slabs if half_res else L))
        S = int(c.num_samples if c.num_samples is not None else tier.num_samples)
        H, W = int(cam.height), int(cam.width)

        # Strict CUDA bounds validation (prevents out-of-bounds shared memory access!)
        if not (1 <= L <= MAX_CUDA_SLABS):
            raise ValueError(f"num_slabs must be in [1, {MAX_CUDA_SLABS}], got {L}")
        if not (1 <= L_hi <= L):
            raise ValueError(f"num_hi_slabs must be in [1, num_slabs={L}], got {L_hi}")
        if not (1 <= S <= MAX_CUDA_SAMPLES):
            raise ValueError(f"num_samples must be in [1, {MAX_CUDA_SAMPLES}], got {S}")
        if H < 16 or W < 16:
            raise ValueError(f"Camera dimensions must be >= 16x16, got {W}x{H}")

        L_lo = L - L_hi
        filter_mode = int(tier.filter_mode if c.filter_mode is None else c.filter_mode)
        max_aniso_taps = int(tier.max_aniso_taps if c.max_aniso_taps is None else c.max_aniso_taps)
        chroma_thresh = 1e6 if (c.shared_rgb_ray is True) else float(tier.chromatic_thresh_px)

        focus_d = float(c.focus_depth if c.focus_depth is not None else sc.default_focus_depth)
        s2mm = float(c.scene_to_mm if c.scene_to_mm is not None else sc.scene_to_mm)
        if focus_d <= 0.0 or s2mm <= 0.0:
            raise ValueError(f"focus_depth ({focus_d}) and scene_to_mm ({s2mm}) must be positive")
        focus_mm = max(focus_d * s2mm, 50.0)
        inv_zf_mm = 1.0 / focus_mm
        eff_efl = float(c.focal_mm if c.focal_mm is not None else lens.efl_mm)
        eff_fnum = float(c.f_number if c.f_number is not None else lens.f_number_native)
        if eff_efl <= 0.0 or eff_fnum <= 0.0:
            raise ValueError(f"focal_mm ({eff_efl}) and f_number ({eff_fnum}) must be positive")
        use_hdr = sc.is_linear_hdr if c.linear_hdr is None else bool(c.linear_hdr)

        f_ref_px = float(W) * (eff_efl / float(c.sensor_w_mm))
        pad = int(min(max(W, H) * tier.guard_band_ratio, tier.max_guard_band))
        pad = ((pad + 15) // 16) * 16
        Wp, Hp = W + 2 * pad, H + 2 * pad
        cx_pad = 0.5 * W + pad
        cy_pad = 0.5 * H + pad

        K_rot = max(4, int(math.ceil(tier.progressive_target_spp / max(S, 1))))

        bufs = lens.export_cuda_buffers(
            focus_mm=focus_mm,
            focal_mm=eff_efl,
            f_number=eff_fnum,
            focus_breathing=c.focus_breathing,
        )
        lens_key = (
            c.lens_id,
            round(focus_mm, 1),
            round(eff_efl, 2),
            round(eff_fnum, 3),
            bool(c.focus_breathing),
        )
        lut = self.workspace.get_or_build_lut(
            lens_key=lens_key,
            buffers=bufs,
            focus_mm=focus_mm,
            S=S,
            K_rot=K_rot,
            iris_blades=int(c.iris_blades),
            iris_rotation_deg=float(c.iris_rotation_deg),
            Nr=64,
        )

        slab_key = (
            id(sc),
            cam.world_to_cam.tobytes(),
            H, W, L, L_hi,
            round(eff_efl, 2),
            round(eff_fnum, 3),
            round(focus_d, 4),
            round(s2mm, 3),
            pad,
            use_hdr,
            round(c.arsinh_sigma, 2),
        )
        can_reuse = reuse_slabs and (self._last_slab_key == slab_key) and (self._last_slab_meta is not None)

        if profile:
            ev_start.record()

        fbuf = self.workspace.get_frame_buffers(H, W, Hp, Wp, L_hi, L_lo)
        s_scratch = self.workspace.get_slab_scratch(L)
        inv_squeeze = 1.0 / max(float(bufs["anamorphic_squeeze"]), 1.0)

        if not can_reuse:
            K_pad = torch.tensor(
                [[f_ref_px, 0.0, cx_pad], [0.0, f_ref_px, cy_pad], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=self.device,
            )
            viewmat = cam.viewmat(device=self.device)[None]

            g_ids, radii, means2d, depths, conics = project_gaussians_packed(
                self._gsplat_w,
                sc.means,
                sc.quats,
                sc.scales,
                sc.opacities,
                viewmat,
                K_pad[None],
                Wp,
                Hp,
                eps2d=0.3,
                near_plane=0.05,
                far_plane=1e10,
                radius_clip=0.0,
            )
            nnz = int(g_ids.numel())
            if nnz == 0:
                out_zero = torch.zeros((H, W, 3), dtype=torch.float32, device=self.device)
                return RenderResult(
                    image=_format_output_tensor(out_zero, c.output_dtype),
                    linear_hdr=out_zero if return_linear else None,
                    stats={
                        "cuda_ms": 0.0,
                        "fps": 0.0,
                        "empty_view": 1.0,
                        "num_gaussians": float(sc.num_gaussians),
                        "spp": float(S),
                    },
                )

            vm_np = cam.world_to_cam
            cam_off = vm_np[:3, :3].T @ vm_np[:3, 3]
            colors_packed = self._ops.eval_sh_packed_cuda(
                sc.means,
                sc.shs,
                g_ids,
                float(cam_off[0]),
                float(cam_off[1]),
                float(cam_off[2]),
                65000.0 if use_hdr else 1.0,
                int(sc.sh_degree),
            )
            opacities_packed = sc.opacities[g_ids]

            nbuf = self.workspace.get_nnz_buffers(nnz, need_split=(L_lo > 0))
            A_mm = eff_efl / (2.0 * max(eff_fnum, 0.5))
            coc_scale = f_ref_px * (A_mm / max(s2mm, 1e-3))
            inv_zf = 1.0 / max(focus_d, 1e-3)

            self._ops.stratify_and_partition_cuda(
                depths,
                radii,
                opacities_packed,
                s_scratch["q_bounds"],
                nbuf["slab_ids"],
                s_scratch["w_sum"],
                s_scratch["w_invz"],
                s_scratch["w_coc"],
                s_scratch["slab_inv_z_mm"],
                s_scratch["slab_abs_coc"],
                s_scratch["slab_band"],
                s_scratch["slab_local"],
                L,
                L_hi,
                float(coc_scale),
                float(inv_zf),
                float(s2mm),
                128.0,
                float(c.arsinh_sigma),
                float(inv_zf_mm),
            )
            if profile:
                ev_proj.record()

            tile_size = 16
            packed_idx = nbuf["packed_idx"]
            if L_lo == 0:
                tw_hi = (Wp + tile_size - 1) // tile_size
                th_hi = (Hp + tile_size - 1) // tile_size
                _, isect_ids, flatten_ids = isect_tiles_compat(
                    self._gsplat_w,
                    means2d, radii, depths, tile_size, tw_hi, th_hi,
                    n_images=L_hi,
                    image_ids=nbuf["slab_ids"], gaussian_ids=packed_idx,
                    conics=conics, opacities=opacities_packed,
                )
                isect_off = self._gsplat_w.isect_offset_encode(isect_ids, L_hi, tw_hi, th_hi)
                slab_rgb_hi, slab_alpha_hi = self._gsplat_w.rasterize_to_pixels(
                    means2d, conics, colors_packed, opacities_packed,
                    Wp, Hp, tile_size, isect_off, flatten_ids, packed=True,
                )
                slab_rgb_lo = slab_alpha_lo = None
            else:
                self._ops.split_gaussians_bands_cuda(
                    nbuf["slab_ids"],
                    s_scratch["slab_band"],
                    s_scratch["slab_local"],
                    means2d, radii, conics,
                    nbuf["hi_slab_ids"], nbuf["hi_radii"],
                    nbuf["lo_slab_ids"], nbuf["lo_radii"],
                    nbuf["lo_means2d"], nbuf["lo_conics"],
                )
                tw_hi = (Wp + tile_size - 1) // tile_size
                th_hi = (Hp + tile_size - 1) // tile_size
                _, isect_hi, flat_hi = isect_tiles_compat(
                    self._gsplat_w,
                    means2d, nbuf["hi_radii"], depths, tile_size, tw_hi, th_hi,
                    n_images=L_hi,
                    image_ids=nbuf["hi_slab_ids"], gaussian_ids=packed_idx,
                    conics=conics, opacities=opacities_packed,
                )
                off_hi = self._gsplat_w.isect_offset_encode(isect_hi, L_hi, tw_hi, th_hi)
                slab_rgb_hi, slab_alpha_hi = self._gsplat_w.rasterize_to_pixels(
                    means2d, conics, colors_packed, opacities_packed,
                    Wp, Hp, tile_size, off_hi, flat_hi, packed=True,
                )

                Wp_lo, Hp_lo = fbuf["Wp_lo"], fbuf["Hp_lo"]
                tw_lo = (Wp_lo + tile_size - 1) // tile_size
                th_lo = (Hp_lo + tile_size - 1) // tile_size
                _, isect_lo, flat_lo = isect_tiles_compat(
                    self._gsplat_w,
                    nbuf["lo_means2d"], nbuf["lo_radii"], depths, tile_size, tw_lo, th_lo,
                    n_images=L_lo,
                    image_ids=nbuf["lo_slab_ids"], gaussian_ids=packed_idx,
                    conics=nbuf["lo_conics"], opacities=opacities_packed,
                )
                off_lo = self._gsplat_w.isect_offset_encode(isect_lo, L_lo, tw_lo, th_lo)
                slab_rgb_lo, slab_alpha_lo = self._gsplat_w.rasterize_to_pixels(
                    nbuf["lo_means2d"], nbuf["lo_conics"], colors_packed, opacities_packed,
                    Wp_lo, Hp_lo, tile_size, off_lo, flat_lo, packed=True,
                )

            if profile:
                ev_rast.record()

            self._fast_ext.pack_and_build_mips_cuda(
                slab_rgb_hi, slab_alpha_hi, fbuf["hi_mips"], fbuf["tile_nonempty_hi"]
            )
            if L_lo > 0 and slab_rgb_lo is not None:
                self._fast_ext.pack_and_build_mips_cuda(
                    slab_rgb_lo, slab_alpha_lo, fbuf["lo_mips"], fbuf["tile_nonempty_lo"]
                )

            self._fast_ext.compute_poly_tile_mask_cuda(
                fbuf["tile_nonempty_hi"],
                fbuf["tile_nonempty_lo"],
                s_scratch["slab_inv_z_mm"],
                s_scratch["slab_band"],
                s_scratch["slab_local"],
                lut.lut_chief,
                lut.lut_meta,
                fbuf["tile_mask"],
                fbuf["tile_max_spread"],
                fbuf["tile_max_chroma"],
                L, H, W, Hp, Wp, fbuf["Hp_lo"], fbuf["Wp_lo"],
                float(f_ref_px), float(cx_pad), float(cy_pad),
                float(c.sensor_w_mm), float(bufs["r_max_mm"]), float(inv_zf_mm), float(inv_squeeze),
            )
            if profile:
                ev_mip.record()

            self._last_slab_key = slab_key
            self._last_slab_meta = {"L": L, "L_hi": L_hi, "L_lo": L_lo, "Hp": Hp, "Wp": Wp}
        else:
            if profile:
                ev_proj.record()
                ev_rast.record()
                ev_mip.record()

        flare_val = float(bufs["anamorphic_flare"] if c.anamorphic_flare is None else c.anamorphic_flare)
        need_linear_out = return_linear or (flare_val > 0.0)
        if need_linear_out:
            tm_mode = 0
        elif not use_hdr:
            tm_mode = 1
        elif c.tonemap == "aces":
            tm_mode = 2
        elif c.tonemap == "reinhard":
            tm_mode = 3
        else:
            tm_mode = 0

        self._fast_ext.fast_polylens_v3_integrate_cuda(
            fbuf["hi_mips"],
            fbuf["lo_mips"],
            s_scratch["slab_inv_z_mm"],
            s_scratch["slab_band"],
            s_scratch["slab_local"],
            fbuf["tile_mask"],
            fbuf["tile_max_spread"],
            fbuf["tile_max_chroma"],
            lut.uv_all,
            lut.lut_r, lut.lut_g, lut.lut_b,
            lut.lut_det, lut.lut_j0, lut.lut_j1,
            lut.lut_chief, lut.lut_meta,
            bufs["barrel_params"],
            lut.center_surv,
            fbuf["out_rgb"],
            H, W, L, S, K_rot, int(c.frame_index),
            float(f_ref_px), float(cx_pad), float(cy_pad),
            float(c.sensor_w_mm), float(bufs["r_max_mm"]),
            float(inv_zf_mm), float(bufs["stop_scale"]), int(c.iris_blades), float(math.radians(c.iris_rotation_deg)),
            float(inv_squeeze),
            float(c.mip_beta), int(filter_mode), int(max_aniso_taps),
            float(chroma_thresh),
            1 if c.enable_sharp_bypass else 0,
            float(c.vignette_strength),
            float(c.exposure), int(tm_mode),
        )

        rgb_cur = fbuf["out_rgb"]
        lin_out = None
        if need_linear_out:
            if flare_val > 0.0:
                rgb_cur = _apply_anamorphic_blue_flare(rgb_cur, flare_val, is_hdr=use_hdr)
            if return_linear:
                lin_out = rgb_cur.clone()
            rgb_disp = apply_tonemap(rgb_cur, linear_hdr=use_hdr, tonemap=c.tonemap, exposure=c.exposure)
        else:
            rgb_disp = rgb_cur.clone()

        out_img = _format_output_tensor(rgb_disp, c.output_dtype)

        stats: Dict[str, float] = {
            "num_gaussians": float(sc.num_gaussians),
            "spp": float(S),
            "num_slabs": float(L),
            "num_hi_slabs": float(L_hi),
            "num_lo_slabs": float(L_lo),
            "focus_depth": focus_d,
            "f_number": eff_fnum,
            "focal_mm": eff_efl,
            "reused_slabs": 1.0 if can_reuse else 0.0,
        }
        if profile:
            ev_int.record()
            torch.cuda.synchronize(self.device)
            setup_ms = float(ev_outer_start.elapsed_time(ev_start))
            proj_ms = float(ev_start.elapsed_time(ev_proj))
            rast_ms = float(ev_proj.elapsed_time(ev_rast))
            mip_ms = float(ev_rast.elapsed_time(ev_mip))
            int_ms = float(ev_mip.elapsed_time(ev_int))
            tot_ms = float(ev_outer_start.elapsed_time(ev_int))
            stats.update({
                "cuda_ms": tot_ms,
                "setup_ms": setup_ms,
                "proj_ms": proj_ms,
                "raster_ms": rast_ms,
                "mip_ms": mip_ms,
                "integrate_ms": int_ms,
                "fps": 1000.0 / max(tot_ms, 1e-4),
                "active_vram_mb": float(torch.cuda.memory_allocated(self.device)) / (1024.0 ** 2),
                "peak_vram_mb": float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 ** 2),
            })

        return RenderResult(image=out_img, linear_hdr=lin_out, stats=stats)

    @torch.no_grad()
    def render_split(
        self,
        cam: Camera,
        cfg: Optional[RenderConfig] = None,
        left_mode: str = "depth_blur_25d",
        right_mode: str = "openlens",
        split_x: float = 0.5,
        scene: Optional[GaussianScene] = None,
        profile: bool = False,
    ) -> RenderResult:
        """Render a vertical 2-way split-curtain comparing any two of:
        'pinhole' | 'depth_blur_25d' | 'openlens'.
        """
        c = cfg or RenderConfig()

        def _run_mode(m: str) -> RenderResult:
            if m == "pinhole":
                return self.render_pinhole(cam, c, scene=scene)
            if m == "depth_blur_25d":
                return self.render_25d_baseline(cam, c, scene=scene)
            if m == "openlens":
                return self.render(cam, c, scene=scene, profile=profile)
            raise ValueError(f"Unknown split mode '{m}'. Use 'pinhole', 'depth_blur_25d', or 'openlens'.")

        if left_mode == right_mode:
            return _run_mode(right_mode)

        res_l = _run_mode(left_mode)
        res_r = _run_mode(right_mode)
        W = res_r.image.shape[1]
        cut = int(max(0, min(W, round(float(split_x) * W))))
        comp = res_r.image.clone()
        if cut > 0:
            comp[:, :cut] = res_l.image[:, :cut]
        stats = dict(res_r.stats)
        left_ms = float(res_l.stats.get("cuda_ms", 0.0))
        right_ms = float(res_r.stats.get("cuda_ms", 0.0))
        total_ms = left_ms + right_ms
        stats["split_x"] = float(split_x)
        stats["left_cuda_ms"] = left_ms
        stats["right_cuda_ms"] = right_ms
        if total_ms > 0.0:
            stats["cuda_ms"] = total_ms
            stats["fps"] = 1000.0 / max(total_ms, 1e-4)
        return RenderResult(image=comp, stats=stats)
