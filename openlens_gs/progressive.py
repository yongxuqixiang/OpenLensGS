"""Zero-rerasterize Progressive Temporal Aperture Accumulator for OpenLensGS.

Interactive camera drag renders at fast Eco (S=16) or Balanced (S=24) using warp-coherent Vogel disks.
As soon as the camera stops moving, ProgressiveAccumulator reuses the cached HDR depth slabs and accumulates
temporally rotated aperture sub-frames in linear radiance space seamlessly up to S=128+ cinema bokeh.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional, Tuple

import torch

from .baselines.depth_blur_25d import apply_tonemap
from .engine import OpenLensEngine, _format_output_tensor
from .types import Camera, GaussianScene, RenderConfig, RenderResult


class ProgressiveAccumulator:
    """Linear-radiance progressive bokeh accumulator backed by FastPolyLens-v3 slab caching."""

    def __init__(self, engine: OpenLensEngine, target_spp: int = 128):
        self.engine = engine
        self.target_spp = int(target_spp)
        self._state_key: Optional[Tuple] = None
        self._accum_linear: Optional[torch.Tensor] = None
        self._num_frames: int = 0
        self._current_spp: int = 0

    def reset(self) -> None:
        self._state_key = None
        self._accum_linear = None
        self._num_frames = 0
        self._current_spp = 0

    @property
    def current_spp(self) -> int:
        return self._current_spp

    @property
    def converged(self) -> bool:
        return self._current_spp >= self.target_spp and self._num_frames > 0

    def _make_key(self, cam: Camera, cfg: RenderConfig, scene: GaussianScene) -> Tuple:
        return (
            id(scene),
            cam.world_to_cam.tobytes(),
            cam.width,
            cam.height,
            cfg.lens_id,
            cfg.f_number,
            cfg.focal_mm,
            cfg.focus_depth,
            cfg.iris_blades,
            cfg.iris_rotation_deg,
            cfg.tier,
            cfg.vignette_strength,
            cfg.focus_breathing,
            cfg.num_slabs,
            cfg.num_samples,
        )

    @torch.no_grad()
    def step(
        self,
        cam: Camera,
        cfg: RenderConfig,
        scene: Optional[GaussianScene] = None,
        profile: bool = False,
    ) -> Tuple[RenderResult, Dict[str, int | bool]]:
        """Advance accumulation by one temporally rotated aperture sub-frame.

        Automatically resets whenever camera pose, lens, focus, aperture, or tier changes.
        """
        sc = scene if scene is not None else self.engine.scene
        if sc is None:
            raise RuntimeError("No scene loaded in OpenLensEngine")

        key = self._make_key(cam, cfg, sc)
        if key != self._state_key:
            self.reset()
            self._state_key = key

        use_hdr = sc.is_linear_hdr if cfg.linear_hdr is None else bool(cfg.linear_hdr)
        if self.converged and self._accum_linear is not None:
            e0 = e1 = None
            if profile:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
            disp = apply_tonemap(self._accum_linear, linear_hdr=use_hdr, tonemap=cfg.tonemap, exposure=cfg.exposure)
            out = _format_output_tensor(disp, cfg.output_dtype)
            stats: Dict[str, float] = {
                "spp": float(self._current_spp),
                "reused_slabs": 1.0,
                "cached_converged": 1.0,
            }
            if profile and e0 is not None and e1 is not None:
                e1.record()
                torch.cuda.synchronize(self.engine.device)
                ms = float(e0.elapsed_time(e1))
                stats["cuda_ms"] = ms
                stats["fps"] = 1000.0 / max(ms, 1e-4)
            res = RenderResult(image=out, linear_hdr=self._accum_linear, stats=stats)
            return res, {
                "current_spp": self._current_spp,
                "target_spp": self.target_spp,
                "num_frames": self._num_frames,
                "converged": True,
            }

        e_tot0 = e_tot1 = None
        if profile:
            e_tot0 = torch.cuda.Event(enable_timing=True)
            e_tot1 = torch.cuda.Event(enable_timing=True)
            e_tot0.record()

        step_cfg = replace(cfg, frame_index=self._num_frames)
        reuse = self._num_frames > 0
        res = self.engine.render(
            cam,
            step_cfg,
            scene=sc,
            profile=False,
            reuse_slabs=reuse,
            return_linear=True,
        )
        assert res.linear_hdr is not None

        self._num_frames += 1
        step_spp = int(round(res.stats.get("spp", 16.0)))
        self._current_spp += step_spp

        if self._accum_linear is None:
            self._accum_linear = res.linear_hdr.clone()
        else:
            alpha = 1.0 / float(self._num_frames)
            self._accum_linear.lerp_(res.linear_hdr, alpha)

        disp = apply_tonemap(self._accum_linear, linear_hdr=use_hdr, tonemap=cfg.tonemap, exposure=cfg.exposure)
        out_img = _format_output_tensor(disp, cfg.output_dtype)

        stats = dict(res.stats)
        stats["spp"] = float(self._current_spp)
        stats["accum_frames"] = float(self._num_frames)
        if profile and e_tot0 is not None and e_tot1 is not None:
            e_tot1.record()
            torch.cuda.synchronize(self.engine.device)
            tot_ms = float(e_tot0.elapsed_time(e_tot1))
            stats["cuda_ms"] = tot_ms
            stats["fps"] = 1000.0 / max(tot_ms, 1e-4)
            stats["active_vram_mb"] = float(torch.cuda.memory_allocated(self.engine.device)) / (1024.0 ** 2)
            stats["peak_vram_mb"] = float(torch.cuda.max_memory_allocated(self.engine.device)) / (1024.0 ** 2)

        return (
            RenderResult(image=out_img, linear_hdr=self._accum_linear, stats=stats),
            {
                "current_spp": self._current_spp,
                "target_spp": self.target_spp,
                "num_frames": self._num_frames,
                "converged": self.converged,
            },
        )
