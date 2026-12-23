"""Portable gsplat import and runtime version-compatibility wrappers.

Targets standard PyPI `gsplat >= 1.5.3` (8-tuple packed projection & `n_images`/`image_ids`/`segmented`
`isect_tiles`), while dynamically adapting to older `gsplat` 1.4.x–1.5.2 (`n_cameras`/`camera_ids`,
no `segmented`) and newer 9-tuple packed projection variants (e.g. gsplat 1.6 / 3DGUT) with AccuTile kwargs.
Users with a custom editable gsplat checkout can optionally set `OPENLENS_GSPLAT_PATH`.
"""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import torch

_GSPLAT_W = None
_PROJ_PARAMS_CACHE: Dict[int, Set[str]] = {}
_ISECT_PARAMS_CACHE: Dict[int, Set[str]] = {}


def import_gsplat_wrapper():
    """Import `gsplat.cuda._wrapper` cleanly with optional `OPENLENS_GSPLAT_PATH` env override."""
    global _GSPLAT_W
    if _GSPLAT_W is not None:
        return _GSPLAT_W

    env_path = os.environ.get("OPENLENS_GSPLAT_PATH", "").strip()
    if env_path and Path(env_path).exists() and env_path not in sys.path:
        sys.path.insert(0, env_path)

    try:
        from gsplat.cuda import _wrapper as gsplat_w
    except ImportError as exc:
        raise ImportError(
            "gsplat >= 1.5.3 is required for OpenLensGS CUDA rendering. "
            "Install it via `pip install 'gsplat>=1.5.3'` (matching your PyTorch/CUDA version) "
            "or point OPENLENS_GSPLAT_PATH to an editable gsplat checkout."
        ) from exc

    _GSPLAT_W = gsplat_w
    return _GSPLAT_W


def _get_callable_params(fn, cache: Dict[int, Set[str]]) -> Set[str]:
    key = id(fn)
    params = cache.get(key)
    if params is None:
        params = set(inspect.signature(fn).parameters.keys())
        cache[key] = params
    return params


def project_gaussians_packed(
    gsplat_w,
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    viewmat: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.05,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Version-agnostic packed projection returning `(gaussian_ids, radii[nnz,2], means2d, depths, conics)`.

    Handles:
      - PyPI gsplat 1.5.x (8-tuple: batch_ids, camera_ids, gaussian_ids, radii, means2d, depths, conics, comp)
      - PyPI gsplat 1.4.x (7/8-tuple, 1D or 2D radii, no `opacities` kwarg)
      - gsplat 1.6 / 3DGUT (9-tuple with `indptr` at index 3 and optional `opacities` kwarg)
    """
    proj_fn = gsplat_w.fully_fused_projection
    proj_params = _get_callable_params(proj_fn, _PROJ_PARAMS_CACHE)

    kwargs = dict(
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed=True,
        calc_compensations=False,
    )
    if "opacities" in proj_params:
        kwargs["opacities"] = opacities

    out = proj_fn(
        means, None, quats, scales, viewmat, K, width, height, **kwargs
    )
    if len(out) == 9:
        # (batch_ids, camera_ids, gaussian_ids, indptr, radii, means2d, depths, conics, compensations)
        g_ids = out[2]
        radii, means2d, depths, conics = out[4], out[5], out[6], out[7]
    elif len(out) == 8:
        # (batch_ids, camera_ids, gaussian_ids, radii, means2d, depths, conics, compensations)
        g_ids = out[2]
        radii, means2d, depths, conics = out[3], out[4], out[5], out[6]
    elif len(out) == 7:
        # Older gsplat (camera_ids, gaussian_ids, radii, means2d, depths, conics, compensations)
        g_ids = out[1]
        radii, means2d, depths, conics = out[2], out[3], out[4], out[5]
    else:
        raise RuntimeError(f"Unsupported gsplat fully_fused_projection return arity: {len(out)}")

    g_ids = g_ids.to(torch.int64)
    if radii.ndim == 1:
        radii = torch.stack([radii, radii], dim=-1).contiguous()
    else:
        radii = radii.contiguous()
    if radii.dtype != torch.int32:
        radii = radii.to(torch.int32)

    return g_ids, radii, means2d.contiguous(), depths.contiguous(), conics.contiguous()


def isect_tiles_compat(
    gsplat_w,
    means2d: torch.Tensor,
    radii: torch.Tensor,
    depths: torch.Tensor,
    tile_size: int,
    tile_w: int,
    tile_h: int,
    n_images: int,
    image_ids: torch.Tensor,
    gaussian_ids: torch.Tensor,
    conics: Optional[torch.Tensor] = None,
    opacities: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Version-agnostic `isect_tiles` dynamically inspecting supported kwargs.

    Handles:
      - PyPI gsplat >= 1.5.3 (`segmented`, `n_images`, `image_ids`)
      - Older PyPI gsplat 1.4.0–1.5.2 (no `segmented`; `n_cameras`, `camera_ids`)
      - AccuTile / 3DGUT builds (`conics`, `opacities`)
    """
    isect_fn = gsplat_w.isect_tiles
    params = _get_callable_params(isect_fn, _ISECT_PARAMS_CACHE)

    kwargs = dict(
        sort=True,
        packed=True,
        gaussian_ids=gaussian_ids,
    )
    if "segmented" in params:
        kwargs["segmented"] = False

    if "n_images" in params:
        kwargs["n_images"] = n_images
    elif "n_cameras" in params:
        kwargs["n_cameras"] = n_images

    if "image_ids" in params:
        kwargs["image_ids"] = image_ids
    elif "camera_ids" in params:
        kwargs["camera_ids"] = image_ids

    if ("conics" in params) and ("opacities" in params) and conics is not None and opacities is not None:
        kwargs["conics"] = conics
        kwargs["opacities"] = opacities

    return isect_fn(means2d, radii, depths, tile_size, tile_w, tile_h, **kwargs)
