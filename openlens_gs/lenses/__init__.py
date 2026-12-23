"""Optical lens models and 8 iconic real/calibrated presets for OpenLensGS."""

from .compound_optics import CompoundLens, OpticalSurface, LAMBDA_RGB
from .polylens_model import PolyLensProfile, build_parity_exponents, eval_basis_and_derivs
from .presets import (
    LENS_CATALOG,
    LensMetadata,
    get_lens,
    get_lens_metadata,
    list_lenses,
    load_custom_lens_json,
    render_lens_psf_preview,
)

__all__ = [
    "CompoundLens",
    "OpticalSurface",
    "LAMBDA_RGB",
    "PolyLensProfile",
    "build_parity_exponents",
    "eval_basis_and_derivs",
    "LENS_CATALOG",
    "LensMetadata",
    "get_lens",
    "get_lens_metadata",
    "list_lenses",
    "load_custom_lens_json",
    "render_lens_psf_preview",
]
