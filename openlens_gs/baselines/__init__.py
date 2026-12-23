"""Baseline renderers (Pinhole 3DGS & 2.5D RGB+D Depth-Blur) for OpenLensGS comparisons."""

from .depth_blur_25d import (
    aces_filmic,
    apply_tonemap,
    reinhard_tonemap,
    render_25d_depth_blur,
    render_pinhole_rgbd,
)

__all__ = [
    "aces_filmic",
    "reinhard_tonemap",
    "apply_tonemap",
    "render_pinhole_rgbd",
    "render_25d_depth_blur",
]
