"""8 iconic real multi-element & calibrated camera lens presets for OpenLensGS."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from .compound_optics import CompoundLens, DATA_DIR
from .polylens_model import PolyLensProfile, build_parity_exponents, eval_basis_and_derivs

PRESET_CACHE_PATH = DATA_DIR / "fitted_presets.json"


@dataclass(frozen=True)
class LensMetadata:
    lens_id: str
    name: str
    short_name: str
    focal_mm: float
    f_number_min: float
    f_number_max: float
    category: str
    provenance: str          # "Prescription-Fitted" | "Empirical Calibrated 5th-Order Profile" | "Stylized Physical Simulation"
    signature: str
    source: str
    anamorphic_squeeze: float = 1.0


LENS_CATALOG: Dict[str, LensMetadata] = {
    "canon_ef50_f18": LensMetadata(
        lens_id="canon_ef50_f18",
        name="Canon EF 50mm f/1.8",
        short_name="EF 50 f/1.8",
        focal_mm=50.0,
        f_number_min=1.8,
        f_number_max=16.0,
        category="Standard Prime",
        provenance="Prescription-Fitted",
        signature="Classic Double-Gauss crisp neutral bokeh",
        source="Optical patent prescription (ef50mm_f1.8.json)",
    ),
    "canon_50mm_f14_raw_cal": LensMetadata(
        lens_id="canon_50mm_f14_raw_cal",
        name="Canon EF 50mm f/1.2L @ f/2.5 (RAW-Calibrated)",
        short_name="50 f/2.5 RAW-Cal",
        focal_mm=50.0,
        f_number_min=2.5,
        f_number_max=16.0,
        category="Calibrated Profile",
        provenance="Empirical Calibrated 5th-Order Profile",
        signature="5th-order polynomial fit from Canon EF 50mm f/1.2L @ f/2.5 CR2 RAW stack (exact native f/2.5, stop-down f/2.5-f/16)",
        source="Empirical 5th-order fit on Canon EF 50mm f/1.2L @ f/2.5 RAW focal stack (native f/2.5 reference, stop_scale=1.0; see fitted_presets.json calibration metadata)",
    ),
    "canon_ef85_f18": LensMetadata(
        lens_id="canon_ef85_f18",
        name="Canon EF 85mm f/1.8 USM",
        short_name="EF 85 f/1.8",
        focal_mm=85.0,
        f_number_min=1.8,
        f_number_max=16.0,
        category="Portrait",
        provenance="Prescription-Fitted",
        signature="Creamy subject separation + natural cat's-eye corners",
        source="Optical patent prescription (ef85mm_f1.8.json)",
    ),
    "petzval_85_swirly": LensMetadata(
        lens_id="petzval_85_swirly",
        name="Petzval-Style 85mm f/1.8 Swirly",
        short_name="Petzval 85",
        focal_mm=85.0,
        f_number_min=1.8,
        f_number_max=16.0,
        category="Vintage Simulation",
        provenance="Stylized Physical Simulation",
        signature="Tangential swirly bokeh + pronounced mechanical corner cat's-eye",
        source="Synthetic 1840-style 4-element Petzval doublet Snell ray-traced prescription",
    ),
    "trioplan_100_bubble": LensMetadata(
        lens_id="trioplan_100_bubble",
        name="Trioplan-Style 100mm f/2.8 Bubble",
        short_name="Trioplan 100",
        focal_mm=100.0,
        f_number_min=2.8,
        f_number_max=16.0,
        category="Vintage Simulation",
        provenance="Stylized Physical Simulation",
        signature="Over-corrected 3rd-order spherical caustic soap-bubble bokeh rings",
        source="EF 100mm f/2.8 base + stylized 3rd-order over-corrected spherical rim caustic",
    ),
    "cooke_anamorphic_2x": LensMetadata(
        lens_id="cooke_anamorphic_2x",
        name="Cooke-Style 2x Anamorphic 50mm f/2.0",
        short_name="Anamorphic 2x",
        focal_mm=50.0,
        f_number_min=2.0,
        f_number_max=16.0,
        category="Cinema Simulation",
        provenance="Stylized Physical Simulation",
        signature="Focus-compensated 2:1 vertical oval bokeh + subtle horizontal blue highlight streak",
        source="EF 50mm base + focus-compensated 2x horizontal pupil squeeze & cyan highlight streak",
        anamorphic_squeeze=2.0,
    ),
    "canon_rf35_f18_macro": LensMetadata(
        lens_id="canon_rf35_f18_macro",
        name="Canon RF 35mm-Style f/1.8 Macro",
        short_name="35mm f/1.8 Macro",
        focal_mm=35.0,
        f_number_min=1.8,
        f_number_max=16.0,
        category="Wide Simulation",
        provenance="Stylized Physical Simulation",
        signature="Wide-angle foreground bokeh + axial chromatic LoCA",
        source="Full-frame Canon EF 35mm f/2.0 prescription (ef35mm_f2.0.json) scaled to f/1.8",
    ),
    "canon_ef100_f28_macro": LensMetadata(
        lens_id="canon_ef100_f28_macro",
        name="Canon EF 100mm f/2.8 Macro",
        short_name="EF 100 Macro",
        focal_mm=100.0,
        f_number_min=2.8,
        f_number_max=16.0,
        category="Tele Macro",
        provenance="Prescription-Fitted",
        signature="Compressed telephoto perspective + clean macro rendering",
        source="Optical patent prescription (ef100mm_f2.8.json)",
    ),
}

_LOADED_PRESETS_CACHE: Dict[Tuple[str, str], PolyLensProfile] = {}
_DISK_JSON_CACHE: Optional[Dict[str, Dict]] = None


def list_lenses() -> List[LensMetadata]:
    """Return metadata for all 8 iconic OpenLensGS lens presets in display order."""
    return list(LENS_CATALOG.values())


def get_lens_metadata(lens_id: str) -> LensMetadata:
    if lens_id not in LENS_CATALOG:
        raise ValueError(f"Unknown lens_id '{lens_id}'. Available: {list(LENS_CATALOG)}")
    return LENS_CATALOG[lens_id]


def _load_fitted_json_table() -> Dict[str, Dict]:
    global _DISK_JSON_CACHE
    if _DISK_JSON_CACHE is None:
        if PRESET_CACHE_PATH.exists():
            _DISK_JSON_CACHE = json.loads(PRESET_CACHE_PATH.read_text())
        else:
            _DISK_JSON_CACHE = {}
    return _DISK_JSON_CACHE


def _fit_single_preset(lens_id: str, device: torch.device) -> PolyLensProfile:
    """Fit a preset from optical prescription JSON / synthetic optics (fallback when cache missing)."""
    meta = get_lens_metadata(lens_id)
    if lens_id == "canon_ef50_f18":
        cl = CompoundLens.from_json(DATA_DIR / "ef50mm_f1.8.json", meta.name)
        return PolyLensProfile.fit_from_compound_lens(
            cl, lens_id, meta.name, meta.f_number_min, source_note=meta.source, device=device
        )
    if lens_id == "canon_ef85_f18":
        cl = CompoundLens.from_json(DATA_DIR / "ef85mm_f1.8.json", meta.name)
        return PolyLensProfile.fit_from_compound_lens(
            cl, lens_id, meta.name, meta.f_number_min, source_note=meta.source, device=device
        )
    if lens_id == "petzval_85_swirly":
        cl = CompoundLens.make_vintage_petzval_85mm()
        return PolyLensProfile.fit_from_compound_lens(
            cl, lens_id, meta.name, meta.f_number_min, source_note=meta.source, device=device
        )
    if lens_id == "trioplan_100_bubble":
        # Start from razor-sharp 100mm f/2.8 base so in-focus subject is tack-sharp, then apply exact
        # over-corrected 3rd-order spherical aberration o(u) = A * u * (1 - 0.355 * |u|^2) -> bright soap-bubble rim!
        cl = CompoundLens.from_json(DATA_DIR / "ef100mm_f2.8.json", meta.name)
        prof = PolyLensProfile.fit_from_compound_lens(
            cl, lens_id, meta.name, meta.f_number_min, bubble_ring_boost=0.45, source_note=meta.source, device=device
        )
        with torch.no_grad():
            ee, oe = prof.even_exps, prof.odd_exps
            a_par = prof.c_o_par_mm[:, ee.index((0, 1, 0))].clone()
            a_perp = prof.c_o_perp_mm[:, oe.index((0, 0, 1))].clone()
            # Boost marginal spherical folding right onto the outer perimeter |u| -> 0.97 (dr/du -> 0!)
            # Slight R/G/B wavelength spread gives classic uncoated triplet chromatic soap-bubble edge glow
            ch_sph = torch.tensor([0.365, 0.355, 0.340], device=device)
            prof.c_o_par_mm[:, ee.index((0, 3, 0))] = -ch_sph * a_par
            prof.c_o_par_mm[:, ee.index((0, 1, 2))] = -ch_sph * a_par
            prof.c_o_perp_mm[:, oe.index((0, 0, 3))] = -ch_sph * a_perp
            prof.c_o_perp_mm[:, oe.index((0, 2, 1))] = -ch_sph * a_perp
            # Gently open barrel so soap bubbles stay round well toward frame corners
            prof.barrel_params.data[1, 2] *= 0.55
            prof.barrel_params.data[2, 2] *= 0.55
        return prof
    if lens_id == "cooke_anamorphic_2x":
        cl = CompoundLens.from_json(DATA_DIR / "ef50mm_f1.8.json", meta.name)
        prof = PolyLensProfile.fit_from_compound_lens(
            cl,
            lens_id,
            meta.name,
            meta.f_number_min,
            anamorphic_squeeze=2.0,
            anamorphic_flare=0.22,
            source_note=meta.source,
            device=device,
        )
        with torch.no_grad():
            prof.barrel_params.data[1, 2] = 0.30
            prof.barrel_params.data[2, 2] = -0.30
        return prof
    if lens_id == "canon_rf35_f18_macro":
        # Full-frame 35mm patent (100% full-frame corner coverage) scaled smoothly from f/2.0 -> f/1.8
        cl = CompoundLens.from_json(DATA_DIR / "ef35mm_f2.0.json", meta.name)
        prof = PolyLensProfile.fit_from_compound_lens(
            cl, lens_id, meta.name, meta.f_number_min, source_note=meta.source, device=device
        )
        with torch.no_grad():
            scale_18 = 2.0 / 1.8
            for i, (pr, pu, pv) in enumerate(prof.even_exps):
                if pu + pv > 0:
                    prof.c_o_par_mm[:, i] *= scale_18
            for i, (pr, pu, pv) in enumerate(prof.odd_exps):
                if pu + pv > 0:
                    prof.c_o_perp_mm[:, i] *= scale_18
        return prof
    if lens_id == "canon_ef100_f28_macro":
        cl = CompoundLens.from_json(DATA_DIR / "ef100mm_f2.8.json", meta.name)
        return PolyLensProfile.fit_from_compound_lens(
            cl, lens_id, meta.name, meta.f_number_min, source_note=meta.source, device=device
        )
    if lens_id == "canon_50mm_f14_raw_cal":
        # Fallback if fitted_presets.json not present yet: load calibrated JSON if present else fit EF50
        raw_json = DATA_DIR / "canon_50mm_f14_raw_cal.json"
        if raw_json.exists():
            return PolyLensProfile.from_dict(json.loads(raw_json.read_text()), device=device)
        cl = CompoundLens.from_json(DATA_DIR / "ef50mm_f1.8.json", meta.name)
        return PolyLensProfile.fit_from_compound_lens(
            cl, lens_id, meta.name, meta.f_number_min, source_note=meta.source, device=device
        )
    raise ValueError(f"Unhandled preset: {lens_id}")


def get_lens(lens_id: str, device: str | torch.device = "cuda") -> PolyLensProfile:
    """Load one of the 8 iconic lenses (cached, <2ms from bundled JSON)."""
    dev = torch.device(device)
    key = (lens_id, str(dev))
    if key in _LOADED_PRESETS_CACHE:
        return _LOADED_PRESETS_CACHE[key]

    table = _load_fitted_json_table()
    if lens_id in table:
        prof = PolyLensProfile.from_dict(table[lens_id], device=dev)
    else:
        prof = _fit_single_preset(lens_id, dev)
    _LOADED_PRESETS_CACHE[key] = prof
    return prof


def load_custom_lens_json(
    json_path: str | Path,
    lens_id: Optional[str] = None,
    f_number_native: float = 2.0,
    device: str | torch.device = "cuda",
) -> PolyLensProfile:
    """Fit and return a PolyLensProfile from any optical prescription JSON file."""
    p = Path(json_path)
    cl = CompoundLens.from_json(p)
    lid = lens_id or p.stem
    return PolyLensProfile.fit_from_compound_lens(
        cl, lens_id=lid, display_name=cl.name, f_number_native=f_number_native, device=device
    )


@torch.no_grad()
def render_lens_psf_preview(
    lens: PolyLensProfile,
    rho: float = 0.80,
    f_number: Optional[float] = None,
    iris_blades: int = 0,
    iris_rotation_deg: float = 0.0,
    defocus_diopters: float = 0.35,
    size: int = 128,
    n_grid: int = 160,
) -> torch.Tensor:
    """Render a crisp RGB [size, size, 3] float32 [0,1] optical PSF histogram preview for UI/diagnostics."""
    dev = lens.c_pf_par.device
    bufs = lens.export_cuda_buffers(focus_mm=2000.0, f_number=f_number)
    stop_scale = float(bufs["stop_scale"])
    squeeze = float(bufs["anamorphic_squeeze"])

    u1 = torch.linspace(-1.0, 1.0, n_grid, device=dev) * stop_scale
    uu, vv = torch.meshgrid(u1, u1, indexing="ij")
    u_par = uu.reshape(-1)
    u_perp = vv.reshape(-1)
    r_t = torch.full_like(u_par, float(rho))

    # 3-stop mechanical cat's-eye mask
    bp = lens.barrel_params
    r2 = r_t * r_t
    r3 = r2 * r_t
    valid = (u_par * u_par + u_perp * u_perp) <= (stop_scale * stop_scale)
    for k in range(3):
        rk = (bp[k, 0].abs().clamp_min(0.05) + bp[k, 1] * r2).clamp_min(0.05)
        ck = 0.0 if k == 0 else (bp[k, 2] * r_t + bp[k, 3] * r3)
        ek = (1.0 + bp[k, 4] * r2).clamp(0.3, 3.0)
        valid = valid & ((ek * (u_par - ck) ** 2 + u_perp ** 2) <= rk * rk)

    # Polygonal iris blades check (inscribed N-gon inside stop_scale disk!)
    if iris_blades >= 5:
        n_b = float(iris_blades)
        rot = math.radians(iris_rotation_deg)
        ang = torch.atan2(u_perp, u_par) - rot
        sector = (2.0 * math.pi) / n_b
        ang_mod = torch.remainder(ang + 0.5 * sector, sector) - 0.5 * sector
        r_poly = (stop_scale * math.cos(math.pi / n_b)) / torch.cos(ang_mod).clamp_min(0.1)
        valid = valid & ((u_par * u_par + u_perp * u_perp) <= r_poly * r_poly)

    u_par = u_par[valid]
    u_perp = u_perp[valid]
    r_t = r_t[valid]
    if u_par.numel() < 4:
        return torch.zeros((size, size, 3), dtype=torch.float32, device=dev)

    phi_e, _, _ = eval_basis_and_derivs(r_t, u_par, u_perp, lens.even_exps)
    phi_o, _, _ = eval_basis_and_derivs(r_t, u_par, u_perp, lens.odd_exps)

    c_tp, c_op = bufs["c_t_par"], bufs["c_o_par"]
    c_tv, c_ov = bufs["c_t_perp"], bufs["c_o_perp"]
    inv_zf = 1.0 / 2000.0
    iz = inv_zf + (defocus_diopters / 1000.0)
    inv_sq = 1.0 / max(squeeze, 1.0)

    # Match exact focus-centered anamorphic squeeze in FastPolyLens-v3 CUDA kernel:
    # pf_x = t_par + inv_zf * o_par, ox_sq = o_par * inv_sq, px = pf_x + (iz - inv_zf) * ox_sq
    tx_raw = torch.einsum("nm,cm->cn", phi_e, c_tp)
    ox_raw = torch.einsum("nm,cm->cn", phi_e, c_op)
    pf_x = tx_raw + inv_zf * ox_raw
    px = pf_x + (iz - inv_zf) * (ox_raw * inv_sq)
    py = torch.einsum("nm,cm->cn", phi_o, c_tv + iz * c_ov)

    cx_g = px[1].mean()
    cy_g = py[1].mean()
    dx = px - cx_g
    dy = py - cy_g

    span = max(float(torch.maximum(dx.abs(), dy.abs()).quantile(0.995).item()) * 1.25, 1e-4)
    img = torch.zeros((3, size * size), dtype=torch.float32, device=dev)
    for c in range(3):
        ix = ((dx[c] / span * 0.45 + 0.5) * (size - 1)).round().long().clamp(0, size - 1)
        iy = ((dy[c] / span * 0.45 + 0.5) * (size - 1)).round().long().clamp(0, size - 1)
        img[c].scatter_add_(0, iy * size + ix, torch.ones_like(ix, dtype=torch.float32))

    img = img.reshape(3, size, size).permute(1, 2, 0)
    # Normalize gently by 99.5th percentile for clean bokeh ring visualization
    p99 = torch.quantile(img[img > 0], 0.995) if (img > 0).any() else torch.tensor(1.0, device=dev)
    img = (img / p99.clamp_min(1e-5)).clamp(0.0, 1.0).pow(1.0 / 1.8)
    return img
