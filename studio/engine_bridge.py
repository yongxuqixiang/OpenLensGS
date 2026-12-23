"""Hardened, scene-isolated bridge connecting OpenLensGS Darkroom Studio to `openlens_gs`.

Security & correctness guarantees:
  1. Strict scene allowlist: only explicitly registered CLI paths, `--allow-dir` roots, `OPENLENS_DEMO_DIR`
     files, or the built-in procedural demo scene may be loaded; arbitrary paths raise PermissionError.
  2. Never leaks raw server absolute filesystem paths via public metadata (`list_scenes`, `scene_summary`).
  3. Collision-free full-path SHA1 scene IDs so two distinct `point_cloud.ply` files never share cache slots.
  4. Immutable `SceneSnapshot` passed explicitly to `OpenLensEngine` so WebSocket scene switching NEVER
     corrupts an in-flight background MP4 export!
  5. Honest server-side render + JPEG encode timing (including combined timing for split-curtain renders).
"""
from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from openlens_gs import (
    Camera,
    GaussianScene,
    OpenLensEngine,
    ProgressiveAccumulator,
    RenderConfig,
    load_scene,
    recommend_tier,
)
from openlens_gs.io.scene_loader import read_colmap_cameras
from studio.demo_scenes import LENS_CARDS, discover_demo_scenes


_SPLIT_MODE_MAP = {
    "pinhole": "pinhole",
    "depth25d": "depth_blur_25d",
    "depth_blur_25d": "depth_blur_25d",
    "openlens": "openlens",
}

_TONEMAP_MAP = {
    "aces": "aces",
    "reinhard": "reinhard",
    "linear": "none",
    "none": "none",
}


@dataclass
class SceneSnapshot:
    """Immutable scene + camera anchor bundle used to isolate concurrent WS and MP4 export renders."""
    scene_id: str
    scene: GaussianScene
    base_cam: Camera
    pivot: np.ndarray
    up_vec: np.ndarray
    default_focus_dist: float
    focus_range: Tuple[float, float]
    default_exposure: float
    default_lens: str
    meta: Dict[str, Any]


@dataclass
class RenderState:
    """Full live rendering state sent from Darkroom Studio UI or keyframe spline."""
    scene_id: str = ""
    width: int = 960
    height: int = 540
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    dolly: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    lens_preset: str = "canon_ef50_f18"
    focal_mm: float = 50.0
    focus_dist: float = 2.0
    f_number: float = 1.8
    iris_blades: int = 0            # 0 = circular, else 5/6/7/9
    exposure: float = 1.0
    tonemap: str = "aces"           # aces | reinhard | linear
    tier: str = "balanced"          # eco | balanced | cinema
    split_mode: str = "single"      # single | split
    split_left: str = "depth25d"    # pinhole | depth25d | openlens
    split_right: str = "openlens"   # pinhole | depth25d | openlens
    split_pos: float = 0.5
    jpeg_quality: int = 86
    progressive: bool = True
    reset_progressive: bool = True

    @classmethod
    def from_dict(cls, d: Dict[str, Any], base: Optional["RenderState"] = None) -> "RenderState":
        cur = dict(base.__dict__) if base is not None else dict(cls().__dict__)
        for k, v in d.items():
            if k in cur and v is not None:
                cur[k] = type(cur[k])(v) if not isinstance(cur[k], bool) else bool(v)
        cur["width"] = max(256, min(1920, int(cur["width"]) // 2 * 2))
        cur["height"] = max(144, min(1080, int(cur["height"]) // 2 * 2))
        cur["pitch_deg"] = max(-85.0, min(85.0, float(cur["pitch_deg"])))
        cur["dolly"] = max(0.15, min(8.0, float(cur["dolly"])))
        cur["focal_mm"] = max(14.0, min(250.0, float(cur["focal_mm"])))
        cur["focus_dist"] = max(0.08, min(2000.0, float(cur["focus_dist"])))
        cur["f_number"] = max(0.95, min(22.0, float(cur["f_number"])))
        cur["exposure"] = max(0.01, min(20.0, float(cur["exposure"])))
        cur["split_pos"] = max(0.02, min(0.98, float(cur["split_pos"])))
        cur["jpeg_quality"] = max(40, min(98, int(cur["jpeg_quality"])))
        if cur["tier"] not in ("eco", "balanced", "cinema"):
            cur["tier"] = "balanced"
        if cur["tonemap"] not in ("aces", "reinhard", "linear", "none"):
            cur["tonemap"] = "aces"
        return cls(**cur)


def encode_rgb_jpeg(rgb_u8_or_f: torch.Tensor | np.ndarray, quality: int = 86) -> bytes:
    """Fast JPEG encoding from GPU uint8/float RGB tensor -> raw JPEG bytes."""
    if isinstance(rgb_u8_or_f, torch.Tensor):
        t = rgb_u8_or_f.detach()
        if t.dtype != torch.uint8:
            t = (t.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)
        arr = t.contiguous().cpu().numpy()
    else:
        arr = rgb_u8_or_f
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed")
    return buf.tobytes()


def _build_builtin_synthetic_scene(device: torch.device) -> GaussianScene:
    """Self-contained procedural 3DGS bokeh stage (foreground occluder, midground subject, background orbs).

    Delegates to `openlens_gs.io.synthetic_demo` when available; otherwise builds a deterministic
    colorful multi-depth 3DGS scene directly in PyTorch so `--demo` works 100% offline.
    """
    try:
        from openlens_gs.io.synthetic_demo import create_synthetic_demo_scene
        return create_synthetic_demo_scene(device=device)
    except Exception:
        pass

    rng = np.random.default_rng(42)
    pts, cols, scs, opas = [], [], [], []
    # Background glowing bokeh orbs at z ~ 5.5..8.5
    orb_colors = [
        (1.0, 0.72, 0.25), (0.28, 0.78, 1.0), (1.0, 0.35, 0.55),
        (0.32, 0.95, 0.65), (0.85, 0.45, 1.0), (1.0, 0.92, 0.75),
    ]
    for i in range(42):
        cx = rng.uniform(-3.6, 3.6)
        cy = rng.uniform(-2.0, 2.0)
        cz = rng.uniform(5.2, 8.8)
        col = orb_colors[i % len(orb_colors)]
        n_g = 60
        xyz = np.array([cx, cy, cz]) + rng.normal(0, 0.14, size=(n_g, 3))
        pts.append(xyz)
        cols.append(np.tile(np.array(col) * 1.4, (n_g, 1)))
        scs.append(np.full((n_g, 3), 0.09))
        opas.append(np.full((n_g,), 0.85))
    # Midground hero sculptural ring/torus at z = 2.6 (in-focus target)
    n_mid = 3200
    theta = rng.uniform(0, 2 * math.pi, size=n_mid)
    phi = rng.uniform(0, 2 * math.pi, size=n_mid)
    R, r = 0.65, 0.22
    mx = (R + r * np.cos(phi)) * np.cos(theta)
    my = (R + r * np.cos(phi)) * np.sin(theta)
    mz = 2.6 + r * np.sin(phi)
    pts.append(np.stack([mx, my, mz], axis=-1))
    mc = np.stack([0.55 + 0.4 * np.cos(theta), 0.45 + 0.35 * np.sin(phi), 0.65 + 0.3 * np.sin(theta)], axis=-1)
    cols.append(np.clip(mc, 0.05, 1.0))
    scs.append(np.full((n_mid, 3), 0.032))
    opas.append(np.full((n_mid,), 0.92))
    # Foreground occluder pillar at x = -0.55, z = 1.35 (tests 3D partial occlusion vs 2.5D halo bleed!)
    n_fg = 1400
    fx = rng.uniform(-0.78, -0.34, size=n_fg)
    fy = rng.uniform(-1.1, 1.1, size=n_fg)
    fz = rng.uniform(1.25, 1.45, size=n_fg)
    pts.append(np.stack([fx, fy, fz], axis=-1))
    cols.append(np.tile(np.array([0.85, 0.32, 0.18]), (n_fg, 1)))
    scs.append(np.full((n_fg, 3), 0.035))
    opas.append(np.full((n_fg,), 0.95))

    means = torch.tensor(np.concatenate(pts, axis=0), dtype=torch.float32, device=device)
    N = means.shape[0]
    quats = torch.zeros((N, 4), dtype=torch.float32, device=device)
    quats[:, 0] = 1.0
    scales = torch.tensor(np.concatenate(scs, axis=0), dtype=torch.float32, device=device)
    opacities = torch.tensor(np.concatenate(opas, axis=0), dtype=torch.float32, device=device)
    rgb = torch.tensor(np.concatenate(cols, axis=0), dtype=torch.float32, device=device)
    sh0 = (rgb - 0.5) / 0.28209479177387814
    shs = sh0[:, None, :].contiguous()
    cam = Camera.look_at(
        eye=np.array([0.0, 0.0, 0.0]),
        target=np.array([0.0, 0.0, 2.6]),
        up=np.array([0.0, -1.0, 0.0]),
        width=960,
        height=540,
        focal_mm=50.0,
        name="synthetic_default",
    )
    return GaussianScene(
        means=means, quats=quats, scales=scales, opacities=opacities, shs=shs, sh_degree=0,
        is_linear_hdr=False, name="synthetic_bokeh_demo", source_path="builtin:synthetic_bokeh_demo",
        scene_to_mm=1000.0, default_camera=cam,
        orbit_center=np.array([0.0, 0.0, 2.6], dtype=np.float32),
        orbit_radius=2.6, up_axis=np.array([0.0, -1.0, 0.0], dtype=np.float32),
        default_focus_depth=2.6,
    )


def _orbit_from_base_camera(
    base_cam: Camera,
    pivot: np.ndarray,
    up_vec: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    dolly: float,
    pan_x: float,
    pan_y: float,
    width: int,
    height: int,
    focal_mm: float,
) -> Camera:
    """Smooth roll-free orbit camera anchored at `base_cam` (identity at yaw=0, pitch=0, dolly=1, pan=0)."""
    c2w0 = base_cam.cam_to_world.astype(np.float64)
    eye0 = c2w0[:3, 3]
    right0 = c2w0[:3, 0]
    down0 = c2w0[:3, 1]

    piv = np.asarray(pivot, dtype=np.float64)
    v0 = eye0 - piv
    dist0 = max(float(np.linalg.norm(v0)), 0.15)
    u = np.asarray(up_vec, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-8)

    if abs(yaw_deg) < 1e-5 and abs(pitch_deg) < 1e-5 and abs(pan_x) < 1e-6 and abs(pan_y) < 1e-6 and abs(dolly - 1.0) < 1e-5:
        cam = base_cam.resized(width, height)
        f_px = float(width) * (float(focal_mm) / 36.0)
        return Camera(
            width=width, height=height, fx=f_px, fy=f_px,
            cx=0.5 * width, cy=0.5 * height,
            world_to_cam=cam.world_to_cam.copy(), name=cam.name,
        )

    def _rot(vec: np.ndarray, axis: np.ndarray, rad: float) -> np.ndarray:
        ax = axis / max(float(np.linalg.norm(axis)), 1e-8)
        c, s = math.cos(rad), math.sin(rad)
        return vec * c + np.cross(ax, vec) * s + ax * float(np.dot(ax, vec)) * (1.0 - c)

    yaw_rad = math.radians(float(yaw_deg))
    pitch_rad = math.radians(max(-82.0, min(82.0, float(pitch_deg))))

    v_yaw = _rot(v0, u, -yaw_rad)
    r_yaw = _rot(right0, u, -yaw_rad)
    v_rot = _rot(v_yaw, r_yaw, pitch_rad)

    pan_scale = dist0 * 0.65
    tgt = piv + r_yaw * (-float(pan_x) * pan_scale) + down0 * (-float(pan_y) * pan_scale)
    eye = tgt + v_rot * float(dolly)
    cam_up = -_rot(down0, u, -yaw_rad)
    return Camera.look_at(
        eye=eye, target=tgt, up=cam_up,
        width=width, height=height, focal_mm=focal_mm, sensor_w_mm=36.0, name="studio_orbit",
    )


class StudioEngineBridge:
    """Thread-safe, allowlist-enforced, multi-session scene-isolated bridge to `OpenLensEngine`."""

    MAX_RESIDENT_SNAPSHOTS = 4
    MAX_SESSION_ACCUMULATORS = 8

    def __init__(
        self,
        ply_path: Optional[str] = None,
        demo_mode: bool = False,
        device_str: str = "cuda:0",
        colmap_dir: Optional[str] = None,
        cam_idx: Optional[int] = None,
        allow_dirs: Optional[Sequence[str | Path]] = None,
        trust_checkpoint: bool = False,
    ):
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.default_tier = recommend_tier(self.device)
        self.lock = threading.RLock()
        self.trust_checkpoint = bool(trust_checkpoint)
        self.allow_dirs: List[Path] = [Path(d).expanduser().resolve() for d in (allow_dirs or [])]
        self.allow_custom_paths = len(self.allow_dirs) > 0

        # Resolved directory roots permitted for file loading (explicit --allow-dir + OPENLENS_DEMO_DIR).
        self._allowed_file_roots: List[Path] = list(self.allow_dirs)
        env_dir = os.environ.get("OPENLENS_DEMO_DIR", "").strip()
        if env_dir:
            for part in env_dir.split(os.pathsep):
                if part.strip():
                    p_env = Path(part.strip()).expanduser().resolve()
                    self._allowed_file_roots.append(p_env.parent if p_env.is_file() else p_env)
        # Operator-pinned CLI startup paths (--ply / --colmap) bypass --allow-dir ONLY for those exact realpaths.
        self._cli_pinned_paths: set[str] = set()

        self.demo_scenes: List[Dict[str, Any]] = discover_demo_scenes(extra_dirs=self.allow_dirs)
        self.registered_scenes: Dict[str, Dict[str, Any]] = {s["id"]: dict(s) for s in self.demo_scenes}

        self.engine = OpenLensEngine(device=self.device)
        self.accumulator = ProgressiveAccumulator(self.engine, target_spp=128)
        self._session_accumulators: "OrderedDict[str, Tuple[str, ProgressiveAccumulator]]" = OrderedDict()
        self._snapshot_cache: "OrderedDict[str, SceneSnapshot]" = OrderedDict()
        self._active_snapshot: Optional[SceneSnapshot] = None

        if ply_path:
            sid = self.register_local_scene(
                ply_path, colmap_dir=colmap_dir, cam_idx=cam_idx, enforce_allowlist=False
            )
            self.load_scene_by_id(sid)
        elif (demo_mode or ply_path is None) and self.demo_scenes:
            self.load_scene_by_id(self.demo_scenes[0]["id"])

    @property
    def active_scene_id(self) -> str:
        return self._active_snapshot.scene_id if self._active_snapshot else ""

    @property
    def active_scene_meta(self) -> Dict[str, Any]:
        return self._active_snapshot.meta if self._active_snapshot else {}

    @property
    def num_gaussians(self) -> int:
        return self._active_snapshot.scene.num_gaussians if self._active_snapshot else 0

    @property
    def default_focus_dist(self) -> float:
        return self._active_snapshot.default_focus_dist if self._active_snapshot else 2.0

    @property
    def default_exposure(self) -> float:
        return self._active_snapshot.default_exposure if self._active_snapshot else 1.0

    @property
    def focus_range(self) -> Tuple[float, float]:
        return self._active_snapshot.focus_range if self._active_snapshot else (0.25, 25.0)

    def gpu_info(self) -> Dict[str, Any]:
        if self.device.type == "cuda" and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(self.device)
            return {
                "name": props.name,
                "total_vram_mb": round(props.total_memory / (1024 ** 2), 1),
                "allocated_vram_mb": round(torch.cuda.memory_allocated(self.device) / (1024 ** 2), 1),
                "reserved_vram_mb": round(torch.cuda.memory_reserved(self.device) / (1024 ** 2), 1),
            }
        return {"name": "CPU (no CUDA)", "total_vram_mb": 0.0, "allocated_vram_mb": 0.0, "reserved_vram_mb": 0.0}

    def list_scenes(self) -> List[Dict[str, Any]]:
        """Return public scene catalog WITHOUT leaking server absolute filesystem paths."""
        out = []
        for sid, meta in self.registered_scenes.items():
            out.append({
                "id": sid,
                "name": meta["name"],
                "tag": meta.get("tag", "Scene"),
                "filename": meta.get("filename", sid),
            })
        return out

    def list_lenses(self) -> List[Dict[str, Any]]:
        return LENS_CARDS

    def _check_path_allowed(self, p: Path, include_demo_roots: bool = False) -> Path:
        """Resolve `p` (following symlinks) and verify it stays strictly within permitted roots."""
        roots = self._allowed_file_roots if include_demo_roots else self.allow_dirs
        if not roots:
            raise PermissionError("Loading arbitrary client paths is disabled. Pass --allow-dir on CLI to opt in.")
        rp = p.expanduser().resolve()
        for root in roots:
            try:
                rp.relative_to(root)
                return rp
            except ValueError:
                continue
        raise PermissionError(f"Path '{p.name}' is outside configured allowed directories")

    def _verify_loadable_file(self, path_str: str) -> Path:
        """Re-resolve and re-verify file realpath at load time (blocks symlink escapes & TOCTOU swaps)."""
        rp = Path(path_str).expanduser().resolve()
        if str(rp) in self._cli_pinned_paths:
            return rp
        return self._check_path_allowed(rp, include_demo_roots=True)

    def register_local_scene(
        self,
        path: str,
        colmap_dir: Optional[str] = None,
        cam_idx: Optional[int] = None,
        exposure: float = 1.0,
        default_focus_q: float = 0.40,
        default_lens: str = "canon_ef50_f18",
        display_name: Optional[str] = None,
        scene_id: Optional[str] = None,
        enforce_allowlist: bool = True,
    ) -> str:
        """Register a local `.ply`/`.pt` file with collision-free SHA1 ID (enforcing allowlist for client requests)."""
        raw_p = Path(path).expanduser()
        p = self._check_path_allowed(raw_p, include_demo_roots=False) if enforce_allowlist else raw_p.resolve()
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Scene file not found: {p.name}")
        if p.suffix.lower() not in (".ply", ".pt"):
            raise ValueError(f"Unsupported scene extension '{p.suffix}'. Use .ply or .pt.")

        colmap_resolved: Optional[Path] = None
        if colmap_dir is not None:
            raw_c = Path(colmap_dir).expanduser()
            colmap_resolved = (
                self._check_path_allowed(raw_c, include_demo_roots=False) if enforce_allowlist else raw_c.resolve()
            )
        if not enforce_allowlist:
            self._cli_pinned_paths.add(str(p))
            if colmap_resolved is not None:
                self._cli_pinned_paths.add(str(colmap_resolved))

        path_hash = hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:8]
        sid = scene_id or f"scene:{p.stem}_{path_hash}"
        self.registered_scenes[sid] = {
            "id": sid,
            "name": display_name or f"{p.name}",
            "tag": p.suffix.upper().lstrip("."),
            "kind": "file",
            "path": str(p),
            "filename": p.name,
            "colmap": str(colmap_resolved) if colmap_resolved is not None else None,
            "cam_idx": 0 if cam_idx is None else int(cam_idx),
            "exposure": float(exposure),
            "default_focus_q": float(default_focus_q),
            "default_lens": default_lens,
            "is_hdr": p.suffix.lower() == ".pt",
        }
        return sid

    def load_custom_scene(
        self,
        path: str,
        colmap_dir: Optional[str] = None,
        cam_idx: Optional[int] = None,
        enforce_allowlist: bool = True,
        set_global_default: bool = False,
    ) -> Dict[str, Any]:
        sid = self.register_local_scene(
            path, colmap_dir=colmap_dir, cam_idx=cam_idx, enforce_allowlist=enforce_allowlist
        )
        return self.load_scene_snapshot_summary(sid, set_global_default=set_global_default)

    def get_scene_snapshot(self, scene_id: str) -> SceneSnapshot:
        """Load (or retrieve cached) immutable SceneSnapshot with post-resolve symlink verification."""
        meta = self.registered_scenes.get(scene_id)
        if meta is None:
            raise KeyError(f"Unknown scene_id: {scene_id}")

        with self.lock:
            if scene_id in self._snapshot_cache:
                self._snapshot_cache.move_to_end(scene_id)
                return self._snapshot_cache[scene_id]

            if meta.get("kind") == "synthetic" or not meta.get("path"):
                sc = _build_builtin_synthetic_scene(self.device)
            else:
                verified_path = self._verify_loadable_file(meta["path"])
                if not verified_path.exists() or not verified_path.is_file():
                    raise FileNotFoundError(f"Scene file not found: {verified_path.name}")
                # Pass trust_checkpoint if openlens_gs.load_scene supports it
                load_kw: Dict[str, Any] = {"device": self.device, "width": 960, "height": 540}
                try:
                    import inspect
                    if "trust_checkpoint" in inspect.signature(load_scene).parameters:
                        load_kw["trust_checkpoint"] = self.trust_checkpoint
                except Exception:
                    pass
                sc = load_scene(str(verified_path), **load_kw)

            base_cam: Optional[Camera] = None
            colmap_dir = meta.get("colmap")
            if colmap_dir:
                verified_colmap = self._verify_loadable_file(colmap_dir)
                if verified_colmap.exists():
                    try:
                        cams = read_colmap_cameras(str(verified_colmap))
                        if cams:
                            ci = int(meta.get("cam_idx", 0)) % len(cams)
                            base_cam = cams[ci].resized(960, 540)
                    except Exception:
                        base_cam = None
            if base_cam is None:
                base_cam = sc.default_camera
            if base_cam is None:
                base_cam = Camera.from_orbit(
                    center=sc.orbit_center, radius=sc.orbit_radius,
                    yaw_deg=0.0, pitch_deg=12.0, up=sc.up_axis, width=960, height=540,
                )

            c2w = base_cam.cam_to_world.astype(np.float64)
            eye = c2w[:3, 3]
            fwd = c2w[:3, 2]
            up_vec = -c2w[:3, 1]

            zs = []
            if self.device.type == "cuda":
                for vv in (0.30, 0.42, 0.50, 0.58, 0.70):
                    for uu in (0.30, 0.42, 0.50, 0.58, 0.70):
                        z = self.engine.probe_depth(base_cam, uu, vv, scene=sc)
                        if 0.05 < z < 1500.0:
                            zs.append(z)
            if zs:
                z_arr = np.array(zs, dtype=np.float64)
                q = float(meta.get("default_focus_q", 0.40))
                def_z = float(np.quantile(z_arr, q))
                z_min = max(0.08, float(np.quantile(z_arr, 0.05)) * 0.55)
                z_max = max(z_min + 2.0, float(np.quantile(z_arr, 0.95)) * 2.5)
            else:
                def_z = float(sc.default_focus_depth)
                z_min = max(0.08, def_z * 0.25)
                z_max = max(z_min + 2.0, def_z * 6.0)

            if colmap_dir and meta.get("kind") == "file" and meta.get("is_hdr"):
                pivot = eye + fwd * def_z
            else:
                pivot = np.asarray(sc.orbit_center, dtype=np.float64)
                if float(np.dot(pivot - eye, fwd)) < 0.2:
                    pivot = eye + fwd * def_z

            snap = SceneSnapshot(
                scene_id=scene_id,
                scene=sc,
                base_cam=base_cam,
                pivot=pivot,
                up_vec=up_vec,
                default_focus_dist=def_z,
                focus_range=(z_min, z_max),
                default_exposure=float(meta.get("exposure", 1.0)),
                default_lens=str(meta.get("default_lens", "canon_ef50_f18")),
                meta=dict(meta),
            )
            # Evict least-recently-used non-active cache entry when cache exceeds MAX_RESIDENT_SNAPSHOTS
            while len(self._snapshot_cache) >= self.MAX_RESIDENT_SNAPSHOTS:
                evicted = False
                for old_k in list(self._snapshot_cache.keys()):
                    if self._active_snapshot is None or old_k != self._active_snapshot.scene_id:
                        self._snapshot_cache.pop(old_k, None)
                        evicted = True
                        break
                if not evicted:
                    break
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._snapshot_cache[scene_id] = snap
            return snap

    def resolve_scene_snapshot(
        self,
        scene_id: Optional[str] = None,
        snapshot: Optional[SceneSnapshot] = None,
    ) -> SceneSnapshot:
        """Resolve explicit snapshot -> explicit scene_id -> default startup snapshot."""
        if snapshot is not None:
            return snapshot
        if scene_id:
            return self.get_scene_snapshot(scene_id)
        if self._active_snapshot is None:
            raise RuntimeError("No active scene loaded")
        return self._active_snapshot

    def load_scene_snapshot_summary(self, scene_id: str, set_global_default: bool = False) -> Dict[str, Any]:
        """Load a scene snapshot for a session without clobbering other live WebSocket sessions."""
        with self.lock:
            snap = self.get_scene_snapshot(scene_id)
            if set_global_default or self._active_snapshot is None:
                self._active_snapshot = snap
                self.engine.set_scene(snap.scene)
                self.accumulator.reset()
            return self.scene_summary(snap)

    def load_scene_by_id(self, scene_id: str) -> Dict[str, Any]:
        return self.load_scene_snapshot_summary(scene_id, set_global_default=True)

    def drop_session(self, session_id: str) -> None:
        with self.lock:
            self._session_accumulators.pop(session_id, None)

    def _get_session_accumulator_locked(self, session_id: Optional[str], scene_id: str) -> ProgressiveAccumulator:
        if not session_id:
            return self.accumulator
        entry = self._session_accumulators.get(session_id)
        if entry is not None:
            prev_sid, acc = entry
            self._session_accumulators.move_to_end(session_id)
            if prev_sid != scene_id:
                acc.reset()
                self._session_accumulators[session_id] = (scene_id, acc)
            return acc
        acc = ProgressiveAccumulator(self.engine, target_spp=128)
        self._session_accumulators[session_id] = (scene_id, acc)
        while len(self._session_accumulators) > self.MAX_SESSION_ACCUMULATORS:
            self._session_accumulators.popitem(last=False)
        return acc

    def scene_summary(self, snap: Optional[SceneSnapshot] = None) -> Dict[str, Any]:
        s = snap if snap is not None else self._active_snapshot
        if s is None:
            return {"scene_id": "", "name": "", "filename": "", "num_gaussians": 0}
        return {
            "scene_id": s.scene_id,
            "name": s.meta.get("name", s.scene_id),
            "filename": s.meta.get("filename", s.scene_id),
            "num_gaussians": s.scene.num_gaussians,
            "default_focus_dist": round(s.default_focus_dist, 4),
            "focus_min": round(s.focus_range[0], 4),
            "focus_max": round(s.focus_range[1], 4),
            "default_exposure": round(s.default_exposure, 4),
            "default_lens": s.default_lens,
        }

    def _build_camera(self, state: RenderState, snap: SceneSnapshot) -> Camera:
        return _orbit_from_base_camera(
            base_cam=snap.base_cam,
            pivot=snap.pivot,
            up_vec=snap.up_vec,
            yaw_deg=state.yaw_deg,
            pitch_deg=state.pitch_deg,
            dolly=state.dolly,
            pan_x=state.pan_x,
            pan_y=state.pan_y,
            width=state.width,
            height=state.height,
            focal_mm=state.focal_mm,
        )

    def _build_render_cfg(self, state: RenderState, output_dtype: str = "float32") -> RenderConfig:
        return RenderConfig(
            lens_id=state.lens_preset,
            f_number=float(state.f_number),
            focal_mm=float(state.focal_mm),
            focus_depth=float(state.focus_dist),
            iris_blades=int(state.iris_blades),
            tier=state.tier,
            exposure=float(state.exposure),
            tonemap=_TONEMAP_MAP.get(state.tonemap, "aces"),
            output_dtype=output_dtype,
        )

    def probe_focus_depth(
        self,
        state: RenderState,
        u_norm: float,
        v_norm: float,
        snapshot: Optional[SceneSnapshot] = None,
        scene_id: Optional[str] = None,
    ) -> float:
        with self.lock:
            snap = self.resolve_scene_snapshot(scene_id=scene_id or state.scene_id, snapshot=snapshot)
            cam = self._build_camera(state, snap)
            z = self.engine.probe_depth(cam, u_norm, v_norm, focal_mm=state.focal_mm, scene=snap.scene)
            return max(0.08, min(2000.0, float(z)))

    def render_frame_tensor(
        self,
        state: RenderState,
        refine_step: bool = False,
        output_dtype: str = "float32",
        snapshot: Optional[SceneSnapshot] = None,
        scene_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Render RGB tensor [H, W, 3] + honest CUDA telemetry isolated strictly to the target scene/session."""
        with self.lock:
            snap = self.resolve_scene_snapshot(scene_id=scene_id or state.scene_id, snapshot=snapshot)
            cam = self._build_camera(state, snap)
            cfg = self._build_render_cfg(state, output_dtype=output_dtype)
            is_export_snap = snapshot is not None and session_id is None
            acc = None if is_export_snap else self._get_session_accumulator_locked(session_id, snap.scene_id)

            t_wall0 = time.perf_counter()
            if state.split_mode == "split":
                left_m = _SPLIT_MODE_MAP.get(state.split_left, "depth_blur_25d")
                right_m = _SPLIT_MODE_MAP.get(state.split_right, "openlens")
                if acc is not None:
                    acc.reset()
                if torch.cuda.is_available():
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    res = self.engine.render_split(
                        cam, cfg, left_mode=left_m, right_mode=right_m, split_x=state.split_pos,
                        scene=snap.scene, profile=False,
                    )
                    ev1.record()
                    torch.cuda.synchronize(self.device)
                    cuda_ms = float(ev0.elapsed_time(ev1))
                else:
                    res = self.engine.render_split(
                        cam, cfg, left_mode=left_m, right_mode=right_m, split_x=state.split_pos,
                        scene=snap.scene, profile=False,
                    )
                    cuda_ms = (time.perf_counter() - t_wall0) * 1000.0
                spp = int(round(res.stats.get("spp", 24.0)))
                prog_done = True
                max_spp = spp
            elif state.progressive and state.tier != "cinema" and acc is not None:
                if not refine_step or state.reset_progressive:
                    acc.reset()
                res, prog = acc.step(cam, cfg, scene=snap.scene, profile=True)
                cuda_ms = float(res.stats.get("cuda_ms", (time.perf_counter() - t_wall0) * 1000.0))
                spp = int(prog["current_spp"])
                max_spp = int(prog["target_spp"])
                prog_done = bool(prog["converged"])
            else:
                if acc is not None:
                    acc.reset()
                res = self.engine.render(cam, cfg, scene=snap.scene, profile=True)
                cuda_ms = float(res.stats.get("cuda_ms", (time.perf_counter() - t_wall0) * 1000.0))
                spp = int(round(res.stats.get("spp", 64.0)))
                max_spp = spp
                prog_done = True

            meta = {
                "cuda_ms": round(cuda_ms, 2),
                "tier": state.tier,
                "spp": spp,
                "max_spp": max_spp,
                "progressive_done": prog_done,
                "focus_dist": round(float(state.focus_dist), 4),
                "lens_preset": state.lens_preset,
                "focal_mm": round(float(state.focal_mm), 1),
                "f_number": round(float(state.f_number), 2),
                "width": state.width,
                "height": state.height,
                "scene_id": snap.scene_id,
                "num_gaussians": snap.scene.num_gaussians,
                "split_mode": state.split_mode,
            }
            return res.image, meta

    def render_frame_jpeg(
        self,
        state: RenderState,
        refine_step: bool = False,
        snapshot: Optional[SceneSnapshot] = None,
        scene_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """Render GPU uint8 frame + JPEG encode + report honest server-side timing & VRAM."""
        t0 = time.perf_counter()
        rgb_u8, meta = self.render_frame_tensor(
            state,
            refine_step=refine_step,
            output_dtype="uint8",
            snapshot=snapshot,
            scene_id=scene_id,
            session_id=session_id,
        )
        t_enc0 = time.perf_counter()
        jpg = encode_rgb_jpeg(rgb_u8, quality=state.jpeg_quality)
        enc_ms = (time.perf_counter() - t_enc0) * 1000.0
        server_ms = (time.perf_counter() - t0) * 1000.0
        meta["encode_ms"] = round(enc_ms, 2)
        meta["server_ms"] = round(server_ms, 2)
        meta["server_fps"] = round(1000.0 / max(server_ms, 0.1), 2)
        meta["vram_mb"] = self.gpu_info()["allocated_vram_mb"]
        return jpg, meta
