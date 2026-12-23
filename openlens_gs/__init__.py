"""OpenLensGS: Real-time multi-element physical camera lens engine for 3D Gaussian Splatting."""

from .version import __version__
from .types import Camera, GaussianScene, RenderConfig, RenderResult, TierSpec, TIER_SPECS
from .io.scene_loader import load_scene, load_ply_scene, load_pt_scene, discover_cameras
from .io.synthetic_demo import create_synthetic_demo_scene, write_synthetic_demo_ply
from .lenses.presets import LENS_CATALOG, LensMetadata, get_lens, get_lens_metadata, list_lenses, load_custom_lens_json
from .lenses.polylens_model import PolyLensProfile
from .engine import OpenLensEngine, recommend_tier
from .progressive import ProgressiveAccumulator

__all__ = [
    "__version__",
    "Camera",
    "GaussianScene",
    "RenderConfig",
    "RenderResult",
    "TierSpec",
    "TIER_SPECS",
    "load_scene",
    "load_ply_scene",
    "load_pt_scene",
    "discover_cameras",
    "create_synthetic_demo_scene",
    "write_synthetic_demo_ply",
    "LENS_CATALOG",
    "LensMetadata",
    "get_lens",
    "get_lens_metadata",
    "list_lenses",
    "load_custom_lens_json",
    "PolyLensProfile",
    "OpenLensEngine",
    "recommend_tier",
    "ProgressiveAccumulator",
]
