"""Core public data structures and hardware tier presets for OpenLensGS."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch


@dataclass
class Camera:
    """Pinhole camera pose and intrinsics in OpenCV convention (+X right, +Y down, +Z forward)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    world_to_cam: np.ndarray  # [4, 4] float32
    name: str = "camera"

    def __post_init__(self) -> None:
        self.world_to_cam = np.asarray(self.world_to_cam, dtype=np.float32)
        if self.world_to_cam.shape != (4, 4):
            raise ValueError(f"world_to_cam must have shape (4, 4), got {self.world_to_cam.shape}")

    def viewmat(self, device: str | torch.device = "cuda") -> torch.Tensor:
        return torch.as_tensor(self.world_to_cam, dtype=torch.float32, device=device)

    def K(self, zoom: float = 1.0, device: str | torch.device = "cuda") -> torch.Tensor:
        return torch.tensor(
            [
                [self.fx * zoom, 0.0, self.cx],
                [0.0, self.fy * zoom, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=device,
        )

    @property
    def cam_to_world(self) -> np.ndarray:
        return np.linalg.inv(self.world_to_cam).astype(np.float32)

    @property
    def position(self) -> np.ndarray:
        R = self.world_to_cam[:3, :3]
        t = self.world_to_cam[:3, 3]
        return (-R.T @ t).astype(np.float32)

    def resized(self, width: int, height: int) -> "Camera":
        sx = float(width) / max(float(self.width), 1.0)
        sy = float(height) / max(float(self.height), 1.0)
        return Camera(
            width=int(width),
            height=int(height),
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            world_to_cam=self.world_to_cam.copy(),
            name=self.name,
        )

    @classmethod
    def look_at(
        cls,
        eye: np.ndarray | Tuple[float, float, float],
        target: np.ndarray | Tuple[float, float, float],
        up: np.ndarray | Tuple[float, float, float] = (0.0, -1.0, 0.0),
        width: int = 1280,
        height: int = 720,
        focal_mm: float = 50.0,
        sensor_w_mm: float = 36.0,
        name: str = "look_at",
    ) -> "Camera":
        """Build an OpenCV Camera looking from `eye` toward `target`.

        Note: `up` is the world-up direction (pointing toward the top of the image).
        OpenCV camera +Y points DOWN, so camera y_axis = -proj_perp(up).
        """
        eye_v = np.asarray(eye, dtype=np.float64)
        tgt_v = np.asarray(target, dtype=np.float64)
        up_v = np.asarray(up, dtype=np.float64)

        fwd = tgt_v - eye_v
        fn = np.linalg.norm(fwd)
        if fn < 1e-8:
            fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            fwd = fwd / fn

        up_n = np.linalg.norm(up_v)
        up_v = up_v / max(up_n, 1e-8)
        if abs(float(np.dot(fwd, up_v))) > 0.995:
            alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(fwd, alt))) > 0.9:
                alt = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            up_v = alt

        right = np.cross(fwd, up_v)
        right = right / max(float(np.linalg.norm(right)), 1e-8)
        down = np.cross(fwd, right)
        down = down / max(float(np.linalg.norm(down)), 1e-8)

        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = right
        c2w[:3, 1] = down
        c2w[:3, 2] = fwd
        c2w[:3, 3] = eye_v
        w2c = np.linalg.inv(c2w).astype(np.float32)

        f_px = float(width) * (float(focal_mm) / float(sensor_w_mm))
        return cls(
            width=int(width),
            height=int(height),
            fx=f_px,
            fy=f_px,
            cx=0.5 * float(width),
            cy=0.5 * float(height),
            world_to_cam=w2c,
            name=name,
        )

    @classmethod
    def from_orbit(
        cls,
        center: np.ndarray | Tuple[float, float, float],
        radius: float,
        yaw_deg: float = 0.0,
        pitch_deg: float = 10.0,
        up: np.ndarray | Tuple[float, float, float] = (0.0, 1.0, 0.0),
        width: int = 1280,
        height: int = 720,
        focal_mm: float = 50.0,
        sensor_w_mm: float = 36.0,
        name: str = "orbit",
    ) -> "Camera":
        """Construct an orbit camera around `center` at spherical `(yaw_deg, pitch_deg)`."""
        ctr = np.asarray(center, dtype=np.float64)
        u_vec = np.asarray(up, dtype=np.float64)
        u_vec = u_vec / max(float(np.linalg.norm(u_vec)), 1e-8)

        # Build orthonormal tangent frame (e1, e2, u_vec)
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(ref, u_vec))) > 0.9:
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        e1 = np.cross(u_vec, ref)
        e1 = e1 / max(float(np.linalg.norm(e1)), 1e-8)
        e2 = np.cross(u_vec, e1)

        yaw = math.radians(yaw_deg)
        pitch = math.radians(max(-85.0, min(85.0, pitch_deg)))
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)

        offset = radius * (cp * (cy * e1 + sy * e2) + sp * u_vec)
        eye = ctr + offset
        return cls.look_at(
            eye=eye,
            target=ctr,
            up=u_vec,
            width=width,
            height=height,
            focal_mm=focal_mm,
            sensor_w_mm=sensor_w_mm,
            name=name,
        )


@dataclass
class GaussianScene:
    """Unified pre-trained 3DGS / 2DGS scene representation on GPU or CPU."""

    means: torch.Tensor       # [N, 3] float32
    quats: torch.Tensor       # [N, 4] float32 normalized (w, x, y, z)
    scales: torch.Tensor      # [N, 3] float32 linear (exp(log_scale))
    opacities: torch.Tensor   # [N] float32 linear (sigmoid(logit))
    shs: torch.Tensor         # [N, K, 3] float32
    sh_degree: int
    is_linear_hdr: bool = False
    name: str = "scene"
    source_path: str = ""
    scene_to_mm: float = 1000.0
    default_camera: Optional[Camera] = None
    orbit_center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    orbit_radius: float = 3.0
    up_axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float32))
    default_focus_depth: float = 3.0
    bbox_min: np.ndarray = field(default_factory=lambda: np.full(3, -1.0, dtype=np.float32))
    bbox_max: np.ndarray = field(default_factory=lambda: np.full(3, 1.0, dtype=np.float32))

    @property
    def num_gaussians(self) -> int:
        return int(self.means.shape[0])

    @property
    def device(self) -> torch.device:
        return self.means.device

    def to(self, device: str | torch.device) -> "GaussianScene":
        dev = torch.device(device)
        return GaussianScene(
            means=self.means.to(dev, non_blocking=True).contiguous(),
            quats=self.quats.to(dev, non_blocking=True).contiguous(),
            scales=self.scales.to(dev, non_blocking=True).contiguous(),
            opacities=self.opacities.to(dev, non_blocking=True).contiguous(),
            shs=self.shs.to(dev, non_blocking=True).contiguous(),
            sh_degree=self.sh_degree,
            is_linear_hdr=self.is_linear_hdr,
            name=self.name,
            source_path=self.source_path,
            scene_to_mm=self.scene_to_mm,
            default_camera=self.default_camera,
            orbit_center=self.orbit_center.copy(),
            orbit_radius=self.orbit_radius,
            up_axis=self.up_axis.copy(),
            default_focus_depth=self.default_focus_depth,
            bbox_min=self.bbox_min.copy(),
            bbox_max=self.bbox_max.copy(),
        )


@dataclass(frozen=True)
class TierSpec:
    """Hardware-tiered acceleration preset configuration."""

    name: str
    num_slabs: int
    num_hi_slabs: int        # Full-res focal band slabs; remaining (num_slabs - num_hi_slabs) are half-res
    num_samples: int
    shared_rgb_ray: bool
    chromatic_thresh_px: float
    filter_mode: int         # 0=None, 1=FastIsotropic, 2=AnisotropicSVD
    max_aniso_taps: int
    guard_band_ratio: float
    max_guard_band: int
    half_res_defocus: bool
    progressive_target_spp: int
    description: str


TIER_SPECS: Dict[str, TierSpec] = {
    "eco": TierSpec(
        name="eco",
        num_slabs=10,
        num_hi_slabs=3,
        num_samples=16,
        shared_rgb_ray=True,
        chromatic_thresh_px=2.50,  # 1st-order achromatic fast-path on center/midframe, full RGB only on strong corner dispersion
        filter_mode=1,
        max_aniso_taps=1,
        guard_band_ratio=0.08,
        max_guard_band=80,
        half_res_defocus=True,
        progressive_target_spp=128,
        description="Low-end / 6-8GB laptop GPUs (GTX 1660 / RTX 3050-3060): <1.0GB VRAM, max FPS",
    ),
    "balanced": TierSpec(
        name="balanced",
        num_slabs=12,
        num_hi_slabs=4,
        num_samples=24,
        shared_rgb_ray=False,
        chromatic_thresh_px=0.35,  # Full 3-ch RGB whenever dispersion >= 0.35px, auto-collapsed when aligned
        filter_mode=1,
        max_aniso_taps=1,
        guard_band_ratio=0.12,
        max_guard_band=128,
        half_res_defocus=True,
        progressive_target_spp=128,
        description="Interactive default (RTX 3060 / 4060 / 4090): >39-41 dB fidelity, real-time interactive",
    ),
    "cinema": TierSpec(
        name="cinema",
        num_slabs=16,
        num_hi_slabs=16,
        num_samples=64,
        shared_rgb_ray=False,
        chromatic_thresh_px=0.20,
        filter_mode=2,
        max_aniso_taps=4,
        guard_band_ratio=0.14,
        max_guard_band=160,
        half_res_defocus=False,
        progressive_target_spp=128,
        description="Offline MP4 export & reference parity: full-res 16 slabs, S=64-128, anisotropic SVD prefilter",
    ),
}


@dataclass
class RenderConfig:
    """User-facing rendering controls for OpenLensEngine."""

    lens_id: str = "canon_ef50_f18"
    f_number: Optional[float] = None          # Continuous f/1.2..f/16 (None = lens wide-open native)
    focal_mm: Optional[float] = None          # Continuous 24..200mm zoom (None = lens native EFL)
    focus_depth: Optional[float] = None       # Focus distance in scene units (None = scene default)
    iris_blades: int = 0                      # 0 = circular, 5/6/7/9 = polygonal bokeh blades
    iris_rotation_deg: float = 0.0
    tier: str = "balanced"                    # "eco" | "balanced" | "cinema"
    exposure: float = 1.0
    tonemap: str = "aces"                     # "aces" | "reinhard" | "none"
    vignette_strength: float = 0.55
    sensor_w_mm: float = 36.0
    scene_to_mm: Optional[float] = None
    linear_hdr: Optional[bool] = None         # None = auto from scene.is_linear_hdr
    output_dtype: str = "float32"             # "float32" | "float16" | "uint8"
    frame_index: int = 0                      # Rotated blue-noise sample set index for progressive rendering
    focus_breathing: bool = True
    anamorphic_flare: Optional[float] = None  # None = auto from lens preset (enabled on Cooke 2x)
    arsinh_sigma: float = 8.0
    mip_beta: float = 0.85

    # Optional expert overrides (default None -> pulled from TierSpec)
    num_slabs: Optional[int] = None
    num_hi_slabs: Optional[int] = None
    num_samples: Optional[int] = None
    half_res_defocus: Optional[bool] = None
    shared_rgb_ray: Optional[bool] = None
    filter_mode: Optional[int] = None
    max_aniso_taps: Optional[int] = None
    use_lut: bool = True                      # True = FastPolyLens-v3 LUT path; False = exact direct eval
    enable_sharp_bypass: bool = True          # S=1 bypass on in-focus tiles

    def resolved_tier(self) -> TierSpec:
        if self.tier not in TIER_SPECS:
            raise ValueError(f"Unknown tier '{self.tier}'. Choose from {list(TIER_SPECS)}.")
        return TIER_SPECS[self.tier]


@dataclass
class RenderResult:
    """Output image and exact per-stage CUDA telemetry."""

    image: torch.Tensor                        # [H, W, 3] float32/float16 [0,1] or uint8 [0,255]
    stats: Dict[str, float]
    linear_hdr: Optional[torch.Tensor] = None  # [H, W, 3] float32 linear HDR (when requested)
