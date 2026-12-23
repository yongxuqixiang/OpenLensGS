"""Portable scene discovery and 8 honestly-categorized optical presets for OpenLensGS Darkroom Studio.

Zero machine-local absolute paths are embedded in this module. External users can run
`openlens-studio --demo` anywhere using the built-in procedural 3DGS demo scene, or point
`OPENLENS_DEMO_DIR` / `--allow-dir` at local `.ply` / `.pt` directories.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


# 8 optical presets across 3 transparent provenance categories:
#   - Prescription-Fitted      : fitted directly from real multi-element optical prescriptions
#   - Empirical Calibrated     : 5th-order polynomial profile fitted to real Canon RAW focal-stack data
#   - Stylized Physical Sim.   : physically parameterized aberration/squeeze simulations
LENS_CARDS: List[Dict[str, Any]] = [
    {
        "id": "canon_ef50_f18",
        "name": "Canon EF 50mm f/1.8",
        "short": "EF 50 f/1.8",
        "category": "Prescription-Fitted",
        "mount": "Double-Gauss",
        "focal_mm": 50.0,
        "min_f": 1.8,
        "max_f": 16.0,
        "default_f": 1.8,
        "default_blades": 7,
        "tag": "Prescription",
        "accent": "#60a5fa",
        "desc": "Prescription-fitted 6-element Double-Gauss prime with neutral circular highlights and mild mechanical cat's-eye corners.",
    },
    {
        "id": "canon_50mm_f14_raw_cal",
        "name": "Canon EF 50mm f/1.2L @ f/2.5 (RAW-Cal)",
        "short": "50 f/2.5 RAW-Cal",
        "category": "Empirical Calibrated",
        "mount": "5th-Order Cal.",
        "focal_mm": 50.0,
        "min_f": 2.5,
        "max_f": 16.0,
        "default_f": 2.5,
        "default_blades": 0,
        "tag": "Empirical RAW",
        "accent": "#f59e0b",
        "desc": "Empirical 5th-order polynomial profile calibrated on a Canon EOS 6D Mark II + EF 50mm f/1.2L @ f/2.5 CR2 RAW focal stack (native f/2.5 reference, stop-down f/2.5–f/16).",
    },
    {
        "id": "canon_ef85_f18",
        "name": "Canon EF 85mm f/1.8 USM",
        "short": "EF 85 Portrait",
        "category": "Prescription-Fitted",
        "mount": "Portrait Tele",
        "focal_mm": 85.0,
        "min_f": 1.8,
        "max_f": 16.0,
        "default_f": 1.8,
        "default_blades": 8,
        "tag": "Prescription",
        "accent": "#a78bfa",
        "desc": "Prescription-fitted portrait telephoto with smooth background separation and natural off-axis cat's-eye vignetting.",
    },
    {
        "id": "petzval_85_swirly",
        "name": "Petzval-Style 85mm f/1.8",
        "short": "Petzval Swirl",
        "category": "Stylized Physical Simulation",
        "mount": "Stylized Petzval",
        "focal_mm": 85.0,
        "min_f": 1.8,
        "max_f": 16.0,
        "default_f": 1.8,
        "default_blades": 0,
        "tag": "Stylized Sim",
        "accent": "#fb923c",
        "desc": "Stylized physical Petzval simulation featuring strong field curvature and tangential astigmatism for swirly vortex bokeh.",
    },
    {
        "id": "trioplan_100_bubble",
        "name": "Trioplan-Style 100mm f/2.8",
        "short": "Trioplan Bubble",
        "category": "Stylized Physical Simulation",
        "mount": "Stylized Triplet",
        "focal_mm": 100.0,
        "min_f": 2.8,
        "max_f": 16.0,
        "default_f": 2.8,
        "default_blades": 0,
        "tag": "Stylized Sim",
        "accent": "#34d399",
        "desc": "Stylized triplet simulation with elevated over-corrected spherical aberration producing bright soap-bubble bokeh rims.",
    },
    {
        "id": "cooke_anamorphic_2x",
        "name": "Cooke-Style 2× Anamorphic 50mm",
        "short": "Anamorphic 2×",
        "category": "Stylized Physical Simulation",
        "mount": "Stylized 2× Cine",
        "focal_mm": 50.0,
        "min_f": 1.6,
        "max_f": 16.0,
        "default_f": 2.0,
        "default_blades": 0,
        "tag": "Stylized 2×",
        "accent": "#38bdf8",
        "desc": "Stylized 2:1 cinema anamorphic simulation combining horizontal pupil squeeze (vertical oval bokeh) with subtle horizontal blue streak.",
    },
    {
        "id": "canon_rf35_f18_macro",
        "name": "RF 35mm-Style f/1.8 Macro",
        "short": "35mm Macro Sim",
        "category": "Stylized Physical Simulation",
        "mount": "Wide Macro",
        "focal_mm": 35.0,
        "min_f": 1.8,
        "max_f": 16.0,
        "default_f": 1.8,
        "default_blades": 9,
        "tag": "Stylized Sim",
        "accent": "#f472b6",
        "desc": "Scaled 35mm wide close-focus simulation with strong foreground separation and axial longitudinal chromatic aberration (LoCA).",
    },
    {
        "id": "canon_ef100_f28_macro",
        "name": "Canon EF 100mm f/2.8 Macro",
        "short": "EF 100 Macro",
        "category": "Prescription-Fitted",
        "mount": "Tele Macro",
        "focal_mm": 100.0,
        "min_f": 2.8,
        "max_f": 16.0,
        "default_f": 2.8,
        "default_blades": 9,
        "tag": "Prescription",
        "accent": "#2dd4bf",
        "desc": "Prescription-fitted flat-field telephoto macro delivering compressed background perspective and high micro-contrast.",
    },
]

LENS_CARD_BY_ID: Dict[str, Dict[str, Any]] = {c["id"]: c for c in LENS_CARDS}

BUILTIN_SYNTHETIC_SCENE: Dict[str, Any] = {
    "id": "synthetic_bokeh_demo",
    "name": "Procedural 3D Bokeh Stage (Built-in)",
    "tag": "Built-in Demo",
    "kind": "synthetic",
    "path": "",
    "filename": "synthetic_bokeh_demo",
    "colmap": None,
    "cam_idx": 0,
    "exposure": 1.0,
    "default_focus_q": 0.42,
    "default_lens": "canon_ef50_f18",
    "is_hdr": False,
}


def _is_within_root(candidate_resolved: Path, root_resolved: Path) -> bool:
    try:
        candidate_resolved.relative_to(root_resolved)
        return True
    except ValueError:
        return False


def discover_demo_scenes(extra_dirs: Optional[Sequence[str | Path]] = None) -> List[Dict[str, Any]]:
    """Discover local `.ply`/`.pt` demo scenes from `OPENLENS_DEMO_DIR` / `extra_dirs`, always
    including the offline built-in procedural 3DGS demo scene so `--demo` works everywhere.

    Symlink safety: every discovered path is resolved via `Path.resolve()` and re-verified to remain
    strictly inside its resolved search root; symlinks escaping the allowed directory are skipped.
    """
    search_dirs: List[Path] = []
    env_dir = os.environ.get("OPENLENS_DEMO_DIR", "").strip()
    if env_dir:
        for part in env_dir.split(os.pathsep):
            if part.strip():
                search_dirs.append(Path(part.strip()).expanduser())
    if extra_dirs:
        for d in extra_dirs:
            search_dirs.append(Path(d).expanduser())

    found: List[Dict[str, Any]] = []
    seen_paths: set[str] = set()
    for root in search_dirs:
        if not root.exists():
            continue
        root_resolved = root.resolve()
        if root_resolved.is_file():
            files = [root_resolved]
            enforce_dir_root: Optional[Path] = root_resolved.parent
        else:
            files = sorted(
                [p for p in root_resolved.rglob("*") if p.suffix.lower() in (".ply", ".pt")]
            )[:64]
            enforce_dir_root = root_resolved

        for p in files:
            try:
                rp_path = p.resolve(strict=True)
            except OSError:
                continue
            if not rp_path.is_file():
                continue
            # Reject symlinks whose resolved target escapes the approved directory root!
            if enforce_dir_root is not None and not _is_within_root(rp_path, enforce_dir_root):
                continue
            rp = str(rp_path)
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            stem = rp_path.stem if rp_path.stem != "point_cloud" else rp_path.parent.parent.name
            sid = f"demo_{len(found)}_{stem}"
            found.append({
                "id": sid,
                "name": f"{stem} ({rp_path.suffix.upper().lstrip('.')})",
                "tag": rp_path.suffix.upper().lstrip("."),
                "kind": "file",
                "path": rp,
                "filename": rp_path.name,
                "colmap": None,
                "cam_idx": 0,
                "exposure": 1.0,
                "default_focus_q": 0.40,
                "default_lens": "canon_ef50_f18",
                "is_hdr": rp_path.suffix.lower() == ".pt",
            })
            if len(found) >= 24:
                break

    # Always append the built-in self-contained procedural 3DGS scene so `--demo` never fails offline!
    found.append(dict(BUILTIN_SYNTHETIC_SCENE))
    return found
