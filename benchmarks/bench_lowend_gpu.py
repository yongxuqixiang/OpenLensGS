"""Portable Speed, Peak VRAM, Fidelity & Analytical Roofline Benchmark for OpenLensGS.

Features:
  - Zero hardcoded local paths: works out-of-the-box on the built-in procedural 3DGS scene, or on any
    user-supplied `.ply` / `.pt` scene via CLI flags (`--ply`, `--hdr-pt`, `--hdr-colmap`) or env vars
    (`OPENLENS_BENCH_PLY`, `OPENLENS_HDR_PT`, `OPENLENS_HDR_COLMAP`, `OPENLENS_V2_ROOT`).
  - `--replot-only` runs 100% offline from an existing JSON without importing any external baseline.
  - Identical outer CUDA event timing boundaries for OpenLensGS and optional PolyLens-v2 reference
    (covering optical parameter export, LUT lookup, slab rasterization, integration, and tone-mapping).
  - Independent `torch.cuda.max_memory_allocated()` (MiB) measurement for every tier including
    `Eco + Progressive (128 spp)` (never borrowing another tier's VRAM!).
  - Clearly labeled Uncalibrated Analytical Roofline Estimates for consumer GPUs using official specs
    (RTX 3050 Laptop 6GB corrected to 144 GB/s 96-bit GDDR6!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Official public hardware specs (FP32 Compute TFLOPS, Memory Bandwidth GB/s, Retail VRAM GB)
GPU_ROOFLINE_SPECS: Dict[str, Dict[str, float | str]] = {
    "RTX_4090_Measured": {"label": "RTX 4090 (Measured Host)", "tflops": 82.6, "bw_gbs": 1008.0, "vram_gb": 24.0},
    "RTX_4060_8GB": {"label": "RTX 4060 8GB (Roofline Est.)", "tflops": 15.1, "bw_gbs": 272.0, "vram_gb": 8.0},
    "RTX_3060_12GB": {"label": "RTX 3060 12GB (Roofline Est.)", "tflops": 12.7, "bw_gbs": 360.0, "vram_gb": 12.0},
    "RTX_3050_Laptop_6GB": {"label": "RTX 3050 Laptop 6GB (Roofline Est.)", "tflops": 7.0, "bw_gbs": 144.0, "vram_gb": 6.0},
}


def compute_psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(((a.float() - b.float()) ** 2).mean().item())
    return float(-10.0 * math.log10(max(mse, 1e-10)))


def compute_ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.float().permute(2, 0, 1).unsqueeze(0)
    y = b.float().permute(2, 0, 1).unsqueeze(0)
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    sig_x = F.avg_pool2d(x * x, 11, stride=1, padding=5) - mu_x * mu_x
    sig_y = F.avg_pool2d(y * y, 11, stride=1, padding=5) - mu_y * mu_y
    sig_xy = F.avg_pool2d(x * y, 11, stride=1, padding=5) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x.clamp_min(0.0) + sig_y.clamp_min(0.0) + c2)
    return float((num / den.clamp_min(1e-8)).mean().item())


def project_consumer_gpu_ms(
    setup_ms: float,
    proj_ms: float,
    raster_ms: float,
    mip_ms: float,
    integrate_ms: float,
    target_tflops: float,
    target_bw_gbs: float,
) -> Dict[str, float]:
    """Uncalibrated analytical roofline estimate from measured RTX 4090 per-stage timings.

    - Memory-bandwidth stages (`proj + raster + mip`): scaled by `BW_4090 / BW_target`
    - Optical integrate stage (`integrate`): scaled by `0.65 * BW_ratio + 0.35 * Compute_ratio`
    - Host/LUT setup (`setup_ms`): kept at 1.0x (CPU/launch overhead)
    """
    bw_ratio = 1008.0 / float(target_bw_gbs)
    comp_ratio = 82.6 / float(target_tflops)
    mem_ms = (proj_ms + raster_ms + mip_ms) * bw_ratio
    int_ms = integrate_ms * (0.65 * bw_ratio + 0.35 * comp_ratio)
    total_ms = setup_ms + mem_ms + int_ms
    return {
        "projected_ms": round(total_ms, 2),
        "projected_fps": round(1000.0 / max(total_ms, 1e-4), 1),
    }


def project_v2_consumer_gpu_ms(v2_ms: float, target_tflops: float, target_bw_gbs: float) -> Dict[str, float]:
    """Uncalibrated analytical roofline estimate for PolyLens-v2 (35% BW-only + 65% mixed 50/50 BW/Compute)."""
    bw_ratio = 1008.0 / float(target_bw_gbs)
    comp_ratio = 82.6 / float(target_tflops)
    est_ms = v2_ms * (0.35 * bw_ratio + 0.65 * (0.50 * bw_ratio + 0.50 * comp_ratio))
    return {
        "projected_ms": round(est_ms, 2),
        "projected_fps": round(1000.0 / max(est_ms, 1e-4), 1),
    }


def make_summary_figure(results: Dict, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.3), dpi=180)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#161a23")
        ax.tick_params(colors="#d7dce5", labelsize=9)
        ax.xaxis.label.set_color("#e6eaf2")
        ax.yaxis.label.set_color("#e6eaf2")
        ax.title.set_color("#ffffff")
        for sp in ax.spines.values():
            sp.set_color("#2e3546")
        ax.grid(True, axis="y", color="#262c3a", linestyle="--", linewidth=0.7, alpha=0.8)

    matrix = results["scaling_matrix"]
    # Pick 500k GS if present, otherwise median Gaussian count
    counts = sorted({r["num_gaussians"] for r in matrix})
    mid_n = 500000 if 500000 in counts else counts[len(counts) // 2]
    max_n = counts[-1]

    rows_mid_720 = [r for r in matrix if r["num_gaussians"] == mid_n and r["resolution"] == "720p"][0]
    rows_mid_1080 = [r for r in matrix if r["num_gaussians"] == mid_n and r["resolution"] == "1080p"][0]
    has_v2 = "polylens_v2" in rows_mid_720["methods"]

    # Panel 1: Measured RTX 4090 FPS (720p & 1080p)
    ax0 = axes[0]
    methods = (["polylens_v2"] if has_v2 else []) + ["cinema", "balanced", "eco"]
    label_map = {
        "polylens_v2": "PolyLens-v2\n(16 slabs, 64spp)",
        "cinema": "OpenLens Cinema\n(16 slabs, 64spp)",
        "balanced": "OpenLens Balanced\n(4+8 slabs, 24spp)",
        "eco": "OpenLens Eco\n(3+7 slabs, 16spp)",
    }
    color_map = {"polylens_v2": "#7c8599", "cinema": "#4f86f7", "balanced": "#2ec4b6", "eco": "#f59e0b"}
    labels = [label_map[m] for m in methods]
    colors = [color_map[m] for m in methods]

    x = np.arange(len(methods))
    w = 0.36
    fps_720 = [rows_mid_720["methods"][m]["fps"] for m in methods]
    fps_1080 = [rows_mid_1080["methods"][m]["fps"] for m in methods]
    b1 = ax0.bar(x - w / 2, fps_720, width=w, color=colors, edgecolor="#ffffff22", label="720p (1280×720)")
    b2 = ax0.bar(x + w / 2, fps_1080, width=w, color=colors, alpha=0.58, hatch="//", edgecolor="#ffffff44", label="1080p (1920×1080)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h + max(fps_720) * 0.02, f"{h:.0f}", ha="center", va="bottom", color="#f1f5f9", fontsize=8.3, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=8.0)
    ax0.set_ylabel("Measured RTX 4090 (48GB) FPS ↑")
    ax0.set_title(f"A. Measured E2E Speed ({mid_n//1000}k GS, EF 50mm)", fontsize=10.2, fontweight="bold", pad=10)
    ax0.set_ylim(0, max(fps_720) * 1.20)
    ax0.legend(facecolor="#161a23", edgecolor="#2e3546", labelcolor="#e6eaf2", fontsize=8.2)

    # Panel 2: Stage Breakdown & Peak PyTorch VRAM (1080p, max_n GS)
    ax1 = axes[1]
    row_max_1080 = [r for r in matrix if r["num_gaussians"] == max_n and r["resolution"] == "1080p"][0]
    st_methods = ["cinema", "balanced", "eco"]
    st_labels = ["Cinema\n(16 full, S=64)", "Balanced\n(4+8, S=24)", "Eco\n(3+7, S=16)"]
    x1 = np.arange(len(st_methods))
    s_ms = np.array([row_max_1080["methods"][m]["setup_ms"] for m in st_methods])
    p_ms = np.array([row_max_1080["methods"][m]["proj_ms"] for m in st_methods])
    r_ms = np.array([row_max_1080["methods"][m]["raster_ms"] for m in st_methods])
    m_ms = np.array([row_max_1080["methods"][m]["mip_ms"] for m in st_methods])
    i_ms = np.array([row_max_1080["methods"][m]["integrate_ms"] for m in st_methods])
    tot_e2e = [row_max_1080["methods"][m]["cuda_ms"] for m in st_methods]
    vrams = [row_max_1080["methods"][m]["peak_vram_mb"] for m in st_methods]

    ax1.bar(x1, s_ms + p_ms, width=0.50, color="#60a5fa", label="Setup + Proj + SH + HistStrat")
    ax1.bar(x1, r_ms, width=0.50, bottom=s_ms + p_ms, color="#34d399", label="gsplat Multi-Res Raster")
    ax1.bar(x1, m_ms, width=0.50, bottom=s_ms + p_ms + r_ms, color="#fbbf24", label="Half4 Mip + TileMask")
    ax1.bar(x1, i_ms, width=0.50, bottom=s_ms + p_ms + r_ms + m_ms, color="#f472b6", label="FastPolyLens-v3 LUT")
    for idx_m, bar_top in enumerate(s_ms + p_ms + r_ms + m_ms + i_ms):
        ax1.text(idx_m, bar_top + 0.4, f"{tot_e2e[idx_m]:.2f} ms\n(Peak {vrams[idx_m]:.0f} MiB)", ha="center", va="bottom", color="#f8fafc", fontsize=8.2, fontweight="bold")
    ymax_b = max(tot_e2e) * 1.35
    if has_v2:
        v2_row = row_max_1080["methods"]["polylens_v2"]
        ax1.axhline(v2_row["cuda_ms"], color="#ef4444", linestyle=":", linewidth=1.6, label=f"PolyLens-v2 ({v2_row['cuda_ms']:.1f} ms, Peak {v2_row['peak_vram_mb']:.0f} MiB)")
        ymax_b = max(ymax_b, v2_row["cuda_ms"] * 1.15)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(st_labels, fontsize=8.5)
    ax1.set_ylabel("Outer E2E Frame Time (ms) ↓")
    ax1.set_title(f"B. Stage Breakdown & Peak VRAM (1080p, {max_n//1000}k GS)", fontsize=10.2, fontweight="bold", pad=10)
    ax1.set_ylim(0, ymax_b)
    ax1.legend(facecolor="#161a23", edgecolor="#2e3546", labelcolor="#e6eaf2", fontsize=7.6, loc="upper right")

    # Panel 3: Measured RTX 4090 vs Uncalibrated Consumer Roofline Estimates (720p, mid_n GS)
    ax2 = axes[2]
    gpu_keys = ["RTX_4090_Measured", "RTX_3060_12GB", "RTX_4060_8GB", "RTX_3050_Laptop_6GB"]
    gpu_short = ["RTX 4090\n48GB (Meas.)", "RTX 3060\n12GB (Est.)", "RTX 4060\n8GB (Est.)", "RTX 3050 6GB\n144GB/s (Est.)"]
    x2 = np.arange(len(gpu_keys))
    w2 = 0.25

    def _get_fps(m: str, gk: str) -> float:
        if gk == "RTX_4090_Measured":
            return float(rows_mid_720["methods"][m]["fps"])
        return float(rows_mid_720["methods"][m]["roofline_projections"][gk]["projected_fps"])

    bal_g = [_get_fps("balanced", g) for g in gpu_keys]
    eco_g = [_get_fps("eco", g) for g in gpu_keys]
    if has_v2:
        v2_g = [_get_fps("polylens_v2", g) for g in gpu_keys]
        ax2.bar(x2 - w2, v2_g, width=w2, color="#7c8599", label="PolyLens-v2 (Ref)")
    ax2.bar(x2, bal_g, width=w2, color="#2ec4b6", label="OpenLens Balanced")
    ax2.bar(x2 + w2, eco_g, width=w2, color="#f59e0b", label="OpenLens Eco")
    for idx_g in range(len(gpu_keys)):
        ax2.text(x2[idx_g] + w2, eco_g[idx_g] + max(eco_g) * 0.02, f"{eco_g[idx_g]:.0f}", ha="center", va="bottom", color="#fcd34d", fontsize=8.2, fontweight="bold")
        ax2.text(x2[idx_g], bal_g[idx_g] + max(eco_g) * 0.015, f"{bal_g[idx_g]:.0f}", ha="center", va="bottom", color="#5eead4", fontsize=7.9)
        if has_v2:
            ax2.text(x2[idx_g] - w2, v2_g[idx_g] + max(eco_g) * 0.015, f"{v2_g[idx_g]:.0f}", ha="center", va="bottom", color="#cbd5e1", fontsize=7.6)
    ax2.axhline(60.0, color="#22c55e", linestyle="--", linewidth=1.4, label="60 FPS Reference Line")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(gpu_short, fontsize=8.1)
    ax2.set_ylabel(f"FPS (720p, {mid_n//1000}k GS) ↑")
    ax2.set_title("C. Measured 4090 vs Uncalibrated Roofline Est.", fontsize=10.2, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(eco_g) * 1.20)
    ax2.legend(facecolor="#161a23", edgecolor="#2e3546", labelcolor="#e6eaf2", fontsize=7.6)

    fig.suptitle(
        "OpenLensGS (FastPolyLens-v3) Outer E2E Performance, Peak PyTorch VRAM & Uncalibrated Roofline Estimates",
        color="#ffffff",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def write_markdown_report(results: Dict, out_md: Path) -> None:
    hw = results["hardware"]
    lines: List[str] = []
    lines.append("# OpenLensGS Acceleration, Peak VRAM & Analytical Roofline Benchmark")
    lines.append("")
    lines.append(f"> **Host GPU (Directly Measured)**: `{hw['measured_gpu']}` (**{hw['measured_vram_gb']} GiB / 48 GB variant**, PyTorch `{hw['torch_version']}`, CUDA `{hw['cuda_version']}`)  ")
    lines.append("> **Timing Scope**: Outer CUDA events wrap the **entire** `render()` call (and full `ProgressiveAccumulator` loop including `lerp_` + tone-mapping) identically for both `OpenLensGS` and `PolyLens-v2`.  ")
    lines.append("> **VRAM Scope**: `Peak VRAM (MiB)` is independent `torch.cuda.max_memory_allocated()` per tier (excluding ~300–500 MiB CUDA driver/context overhead).  ")
    lines.append("> **Consumer GPU Columns (`RTX 3060`, `RTX 4060`, `RTX 3050 Laptop 6GB`)**: **Uncalibrated Analytical Roofline Estimates** derived from measured RTX 4090 per-stage timings using official NVIDIA specs (including corrected `144 GB/s` 96-bit bandwidth for RTX 3050 Laptop 6GB) — NOT physical measurements on those cards.")
    lines.append("")
    lines.append("## 1. Scaling Matrix (`720p` & `1080p`, Invariant Camera & Focus Across Gaussian Counts)")
    lines.append("")
    lines.append("| Config | Method | RTX 4090 E2E ms ↓ | RTX 4090 FPS ↑ | Speedup vs v2 | Stage (Setup/Proj/Rast/Mip/Int ms) | Peak VRAM (MiB) | PSNR vs v2 ↑ | SSIM vs v2 ↑ | RTX 3060 (Est.) | RTX 4060 (Est.) | RTX 3050 6GB (Est.) |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")

    for entry in results["scaling_matrix"]:
        tag = f"{entry['resolution']} / {entry['num_gaussians']//1000}k GS"
        for mkey, mname in [
            ("polylens_v2", "PolyLens-v2 (16 slabs, 64spp)"),
            ("cinema", "OpenLens Cinema (16 slabs, 64spp)"),
            ("balanced", "OpenLens Balanced (4+8 slabs, 24spp)"),
            ("eco", "OpenLens Eco (3+7 slabs, 16spp)"),
            ("eco_progressive_128", "OpenLens Eco+Prog (128spp total)"),
        ]:
            if mkey not in entry["methods"]:
                continue
            m = entry["methods"][mkey]
            if mkey == "polylens_v2":
                stg = "—"
                psnr_s, ssim_s = "∞ (Ref)", "1.0000"
            elif mkey == "eco_progressive_128":
                stg = f"step0 {m['step0_ms']:.2f} + {m['num_steps']-1}×{m['refine_ms']:.2f}"
                psnr_s = f"{m['psnr_vs_v2']:.2f} dB" if "psnr_vs_v2" in m else "—"
                ssim_s = f"{m['ssim_vs_v2']:.4f}" if "ssim_vs_v2" in m else "—"
            else:
                stg = f"{m['setup_ms']:.2f}/{m['proj_ms']:.2f}/{m['raster_ms']:.2f}/{m['mip_ms']:.2f}/{m['integrate_ms']:.2f}"
                psnr_s = f"{m['psnr_vs_v2']:.2f} dB" if "psnr_vs_v2" in m else "—"
                ssim_s = f"{m['ssim_vs_v2']:.4f}" if "ssim_vs_v2" in m else "—"

            rp = m.get("roofline_projections", {})
            f3060 = f"{rp['RTX_3060_12GB']['projected_fps']:.0f} FPS" if "RTX_3060_12GB" in rp else "—"
            f4060 = f"{rp['RTX_4060_8GB']['projected_fps']:.0f} FPS" if "RTX_4060_8GB" in rp else "—"
            f3050 = f"{rp['RTX_3050_Laptop_6GB']['projected_fps']:.0f} FPS" if "RTX_3050_Laptop_6GB" in rp else "—"
            spd = f"{m['speedup_vs_v2']:.2f}×" if ("speedup_vs_v2" in m and mkey != "polylens_v2") else ("1.00×" if mkey == "polylens_v2" else "—")
            lines.append(
                f"| {tag} | **{mname}** | {m['cuda_ms']:.2f} | **{m['fps']:.1f}** | **{spd}** | `{stg}` | {m['peak_vram_mb']:.0f} | {psnr_s} | {ssim_s} | {f3060} | {f4060} | {f3050} |"
            )

    if results.get("hdr_fidelity_check"):
        lines.append("")
        lines.append("## 2. Linear HDR Fidelity Cross-Check (720p, Independent Peak VRAM per Tier)")
        lines.append("")
        lines.append("| Lens | Method | RTX 4090 E2E ms ↓ | RTX 4090 FPS ↑ | Speedup vs v2 | Peak VRAM (MiB) | PSNR vs v2 (S=64) ↑ | SSIM vs v2 ↑ |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for entry in results["hdr_fidelity_check"]:
            lid = entry["lens_id"]
            for mkey, mname in [
                ("polylens_v2", "PolyLens-v2 (Ref)"),
                ("cinema", "OpenLens Cinema"),
                ("balanced", "OpenLens Balanced"),
                ("eco", "OpenLens Eco"),
                ("eco_progressive_128", "OpenLens Eco+Prog (128spp)"),
            ]:
                if mkey not in entry["methods"]:
                    continue
                m = entry["methods"][mkey]
                psnr_s = "∞ (Ref)" if mkey == "polylens_v2" else (f"{m['psnr_vs_v2']:.2f} dB" if "psnr_vs_v2" in m else "—")
                ssim_s = "1.0000" if mkey == "polylens_v2" else (f"{m['ssim_vs_v2']:.4f}" if "ssim_vs_v2" in m else "—")
                spd = "1.00×" if mkey == "polylens_v2" else (f"{m['speedup_vs_v2']:.2f}×" if "speedup_vs_v2" in m else "—")
                lines.append(
                    f"| `{lid}` | **{mname}** | {m['cuda_ms']:.2f} | **{m['fps']:.1f}** | **{spd}** | {m['peak_vram_mb']:.0f} | {psnr_s} | {ssim_s} |"
                )

    lines.append("")
    lines.append("## 3. Analytical Roofline Model Disclosure (Uncalibrated Estimates)")
    lines.append("- **OpenLensGS (`v3`)**: $t_{\\text{est}} = t_{\\text{setup}} + (t_{\\text{proj}} + t_{\\text{rast}} + t_{\\text{mip}})\\cdot B + t_{\\text{int}}\\cdot(0.65 B + 0.35 C)$, where $B = 1008 / \\text{BW}_{\\text{target}}$ and $C = 82.6 / \\text{TFLOPS}_{\\text{target}}$.")
    lines.append("- **PolyLens-v2 (`v2`)**: $t_{\\text{est}} = t_{v2}\\cdot[0.35 B + 0.65(0.50 B + 0.50 C)]$ (heuristic split reflecting ~65% compute-heavy polynomial integration and ~35% raster/mip overhead).")
    lines.append("- **Reference Specs Used**: RTX 4090 reference compute/BW (`82.6 TFLOPS`, `1008 GB/s`; measured on 48GB host variant), RTX 3060 12GB (`12.7 TFLOPS`, `360 GB/s`), RTX 4060 8GB (`15.1 TFLOPS`, `272 GB/s`), RTX 3050 Laptop 6GB (`7.0 TFLOPS`, **`144 GB/s`** 96-bit GDDR6).")
    lines.append("- These projections are uncalibrated analytical estimates (not physical consumer card measurements); actual laptop FPS varies with TGP limits and driver overhead.")
    out_md.write_text("\n".join(lines) + "\n")


def _try_load_polylens_v2(v2_root: Optional[str], lens_gs_root: Optional[str]):
    """Lazily import reference PolyLens-v2 ONLY when explicitly requested via CLI/env."""
    if not v2_root:
        return None
    v2_src = Path(v2_root) / "src"
    if not v2_src.exists():
        v2_src = Path(v2_root)
    if not (v2_src / "polylens_renderer.py").exists():
        return None
    if str(v2_src) not in sys.path:
        sys.path.insert(0, str(v2_src))
    if lens_gs_root:
        for sub in (Path(lens_gs_root) / "src", Path(lens_gs_root) / "baselines" / "gsplat_3dgut"):
            if sub.exists() and str(sub) not in sys.path:
                sys.path.insert(0, str(sub))
    from compound_optics import CompoundLens
    from ply_io import CameraSpec, GaussianSceneData
    from polylens import PolyLensModel
    from polylens_renderer import PolyLensRenderConfig, render_polylens_cuda
    return {
        "CompoundLens": CompoundLens,
        "CameraSpec": CameraSpec,
        "GaussianSceneData": GaussianSceneData,
        "PolyLensModel": PolyLensModel,
        "PolyLensRenderConfig": PolyLensRenderConfig,
        "render_polylens_cuda": render_polylens_cuda,
    }


def run_benchmark(
    device_str: str = "cuda:0",
    ply_path: Optional[str] = None,
    hdr_pt_path: Optional[str] = None,
    hdr_colmap_dir: Optional[str] = None,
    v2_root: Optional[str] = None,
    lens_gs_root: Optional[str] = None,
    trust_checkpoint: bool = False,
) -> Dict:
    from openlens_gs import OpenLensEngine, ProgressiveAccumulator, RenderConfig, create_synthetic_demo_scene
    from openlens_gs.io.scene_loader import read_colmap_cameras

    dev = torch.device(device_str)
    engine = OpenLensEngine(device=dev)
    props = torch.cuda.get_device_properties(dev)

    v2 = _try_load_polylens_v2(v2_root, lens_gs_root)
    pl_v2_ef50 = pl_v2_petz = None
    if v2 is not None:
        cl_ef50 = v2["CompoundLens"].load_preset("canon_ef50_f18")
        pl_v2_ef50, _ = v2["PolyLensModel"].fit_from_compound_lens(cl_ef50, focus_mm=2000.0, device=dev)
        cl_petz = v2["CompoundLens"].make_vintage_petzval_85mm()
        pl_v2_petz, _ = v2["PolyLensModel"].fit_from_compound_lens(cl_petz, focus_mm=2000.0, device=dev)

    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    use_real_ply = bool(ply_path and Path(ply_path).exists())
    counts_list = (100_000, 500_000, 1_000_000) if use_real_ply else (16_000, 100_000)

    scaling_matrix = []
    for n_gs in counts_list:
        if use_real_ply:
            # load_ply_scene computes default_camera, focus_depth, and scene_to_mm BEFORE max_gaussians subsampling!
            sc = engine.load_scene(ply_path, width=1280, height=720, max_gaussians=n_gs)
            scene_tag = Path(ply_path).stem
        else:
            sc = create_synthetic_demo_scene(num_gaussians=n_gs, seed=42, device=dev, width=1280, height=720, linear_hdr=False)
            engine.set_scene(sc)
            scene_tag = "builtin_synthetic_bench"

        focus_d = float(sc.default_focus_depth)
        s2mm = float(sc.scene_to_mm)
        sc_v2 = v2["GaussianSceneData"](sc.means, sc.quats, sc.scales, sc.opacities, sc.shs, sc.sh_degree) if v2 else None

        for res_name, (W, H) in [("720p", (1280, 720)), ("1080p", (1920, 1080))]:
            cam = sc.default_camera.resized(W, H)
            methods_entry: Dict[str, Dict] = {}
            ref_v2 = None
            v2_ms = None

            # 1. Reference PolyLens-v2 (identical outer CUDA event timing!)
            ref_v2_cpu = None
            if v2 is not None and sc_v2 is not None and pl_v2_ef50 is not None:
                cam_v2 = v2["CameraSpec"](cam.name, W, H, cam.fx, cam.fy, cam.cx, cam.cy, cam.world_to_cam)
                cfg_v2 = v2["PolyLensRenderConfig"](num_slabs=16, num_samples=64, linear_hdr=False)
                engine.workspace.clear()
                gc.collect()
                torch.cuda.empty_cache()
                for _ in range(3):
                    v2["render_polylens_cuda"](sc_v2, cam_v2, pl_v2_ef50, focus_d, s2mm, cfg_v2)
                torch.cuda.reset_peak_memory_stats(dev)
                tv2 = []
                ref_v2 = None
                for _ in range(12):
                    e0.record()
                    ref_v2, _ = v2["render_polylens_cuda"](sc_v2, cam_v2, pl_v2_ef50, focus_d, s2mm, cfg_v2)
                    e1.record()
                    torch.cuda.synchronize(dev)
                    tv2.append(float(e0.elapsed_time(e1)))
                v2_ms = float(np.median(tv2))
                v2_peak = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
                if ref_v2 is not None:
                    ref_v2_cpu = ref_v2.detach().cpu()
                    del ref_v2
                methods_entry["polylens_v2"] = {
                    "cuda_ms": round(v2_ms, 2),
                    "fps": round(1000.0 / v2_ms, 1),
                    "speedup_vs_v2": 1.0,
                    "peak_vram_mb": round(v2_peak, 1),
                    "roofline_projections": {
                        gk: project_v2_consumer_gpu_ms(v2_ms, float(gs["tflops"]), float(gs["bw_gbs"]))
                        for gk, gs in GPU_ROOFLINE_SPECS.items()
                        if gk != "RTX_4090_Measured"
                    },
                }

            # 2. OpenLensGS Cinema, Balanced, Eco — identical outer E2E timing + independent Peak VRAM!
            for tier in ("cinema", "balanced", "eco"):
                engine.workspace.clear()
                gc.collect()
                torch.cuda.empty_cache()
                cfg = RenderConfig(
                    lens_id="canon_ef50_f18",
                    tier=tier,
                    focus_depth=focus_d,
                    scene_to_mm=s2mm,
                    focus_breathing=False,
                )
                for _ in range(5):
                    engine.render(cam, cfg, profile=False)
                torch.cuda.reset_peak_memory_stats(dev)
                # Outer E2E timings (exact same boundary as PolyLens-v2!)
                outer_ms = []
                img_last = None
                r_tmp = None
                for _ in range(20):
                    e0.record()
                    r_tmp = engine.render(cam, cfg, profile=False)
                    e1.record()
                    torch.cuda.synchronize(dev)
                    outer_ms.append(float(e0.elapsed_time(e1)))
                    img_last = r_tmp.image
                peak_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
                active_mb = float(torch.cuda.memory_allocated(dev)) / (1024.0 ** 2)
                med_outer = float(np.median(outer_ms))

                # Separate stage breakdown pass
                st_runs = [engine.render(cam, cfg, profile=True).stats for _ in range(10)]
                med_s = float(np.median([r["setup_ms"] for r in st_runs]))
                med_p = float(np.median([r["proj_ms"] for r in st_runs]))
                med_r = float(np.median([r["raster_ms"] for r in st_runs]))
                med_m = float(np.median([r["mip_ms"] for r in st_runs]))
                med_i = float(np.median([r["integrate_ms"] for r in st_runs]))

                rooflines = {
                    gk: project_consumer_gpu_ms(med_s, med_p, med_r, med_m, med_i, float(gs["tflops"]), float(gs["bw_gbs"]))
                    for gk, gs in GPU_ROOFLINE_SPECS.items()
                    if gk != "RTX_4090_Measured"
                }
                entry_t: Dict[str, object] = {
                    "cuda_ms": round(med_outer, 2),
                    "fps": round(1000.0 / med_outer, 1),
                    "setup_ms": round(med_s, 2),
                    "proj_ms": round(med_p, 2),
                    "raster_ms": round(med_r, 2),
                    "mip_ms": round(med_m, 2),
                    "integrate_ms": round(med_i, 2),
                    "active_vram_mb": round(active_mb, 1),
                    "peak_vram_mb": round(peak_mb, 1),
                    "roofline_projections": rooflines,
                }
                if v2_ms is not None and ref_v2_cpu is not None and img_last is not None:
                    img_cpu = img_last.detach().cpu()
                    entry_t["speedup_vs_v2"] = round(v2_ms / med_outer, 2)
                    entry_t["psnr_vs_v2"] = round(compute_psnr(img_cpu, ref_v2_cpu), 2)
                    entry_t["ssim_vs_v2"] = round(compute_ssim(img_cpu, ref_v2_cpu), 4)
                    del img_cpu
                methods_entry[tier] = entry_t
                del r_tmp, img_last
                gc.collect()
                torch.cuda.empty_cache()

            # 3. Eco + Progressive (128 spp): INDEPENDENT Peak VRAM & outer E2E timing (including lerp + tonemap!)
            engine.workspace.clear()
            gc.collect()
            torch.cuda.empty_cache()
            cfg_e = RenderConfig(lens_id="canon_ef50_f18", tier="eco", focus_depth=focus_d, scene_to_mm=s2mm, focus_breathing=False)
            # Warmup 1 full progressive cycle
            acc_warm = ProgressiveAccumulator(engine, target_spp=128)
            while not acc_warm.converged:
                acc_warm.step(cam, cfg_e, profile=False)
            del acc_warm
            engine.workspace.clear()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

            acc = ProgressiveAccumulator(engine, target_spp=128)
            step_ms = []
            res_p = None
            prog_info = None
            e_prog0, e_prog1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e_prog0.record()
            while not acc.converged:
                e0.record()
                res_p, prog_info = acc.step(cam, cfg_e, profile=False)
                e1.record()
                torch.cuda.synchronize(dev)
                step_ms.append(float(e0.elapsed_time(e1)))
            e_prog1.record()
            torch.cuda.synchronize(dev)
            tot_p = float(e_prog0.elapsed_time(e_prog1))
            prog_peak_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
            prog_active_mb = float(torch.cuda.memory_allocated(dev)) / (1024.0 ** 2)
            ref_med = float(np.median(step_ms[1:])) if len(step_ms) > 1 else step_ms[0]

            prog_entry: Dict[str, object] = {
                "cuda_ms": round(tot_p, 2),
                "fps": round(1000.0 / tot_p, 1),
                "step0_ms": round(step_ms[0], 2),
                "refine_ms": round(ref_med, 2),
                "num_steps": int(prog_info["num_frames"]),
                "spp": int(prog_info["current_spp"]),
                "active_vram_mb": round(prog_active_mb, 1),
                "peak_vram_mb": round(prog_peak_mb, 1),
                "roofline_projections": {
                    gk: project_consumer_gpu_ms(
                        methods_entry["eco"]["setup_ms"] * int(prog_info["num_frames"]),
                        methods_entry["eco"]["proj_ms"],
                        methods_entry["eco"]["raster_ms"],
                        methods_entry["eco"]["mip_ms"],
                        methods_entry["eco"]["integrate_ms"] + (int(prog_info["num_frames"]) - 1) * ref_med,
                        float(gs["tflops"]),
                        float(gs["bw_gbs"]),
                    )
                    for gk, gs in GPU_ROOFLINE_SPECS.items()
                    if gk != "RTX_4090_Measured"
                },
            }
            if v2_ms is not None and ref_v2_cpu is not None and res_p is not None:
                res_p_cpu = res_p.image.detach().cpu()
                prog_entry["speedup_vs_v2"] = round(v2_ms / tot_p, 2)
                prog_entry["psnr_vs_v2"] = round(compute_psnr(res_p_cpu, ref_v2_cpu), 2)
                prog_entry["ssim_vs_v2"] = round(compute_ssim(res_p_cpu, ref_v2_cpu), 4)
                del res_p_cpu
            methods_entry["eco_progressive_128"] = prog_entry
            del acc, res_p, ref_v2_cpu
            engine.workspace.clear()
            gc.collect()
            torch.cuda.empty_cache()

            scaling_matrix.append({
                "scene": scene_tag,
                "num_gaussians": int(sc.num_gaussians),
                "resolution": res_name,
                "width": W,
                "height": H,
                "lens_id": "canon_ef50_f18",
                "camera_focus_depth": round(focus_d, 4),
                "scene_to_mm": round(s2mm, 3),
                "methods": methods_entry,
            })
            v2_str = f"v2={v2_ms:5.2f}ms" if v2_ms is not None else "v2=N/A"
            print(
                f"[{res_name} {sc.num_gaussians//1000:4d}k] {v2_str} | "
                f"cin={methods_entry['cinema']['cuda_ms']:5.2f}ms ({methods_entry['cinema']['peak_vram_mb']:.0f}MiB) | "
                f"bal={methods_entry['balanced']['cuda_ms']:4.2f}ms ({methods_entry['balanced']['fps']:.0f}FPS, {methods_entry['balanced']['peak_vram_mb']:.0f}MiB) | "
                f"eco={methods_entry['eco']['cuda_ms']:4.2f}ms ({methods_entry['eco']['fps']:.0f}FPS, {methods_entry['eco']['peak_vram_mb']:.0f}MiB) | "
                f"eco+prog={tot_p:5.2f}ms (peak={prog_peak_mb:.0f}MiB)"
            )

        # Free scaling scene tensors before next Gaussian count or HDR section!
        del sc, sc_v2
        engine.scene = None
        engine._last_slab_key = None
        engine._last_slab_meta = None
        engine.workspace.clear()
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Optional Linear HDR Fidelity Cross-Check (strict opt-in --trust-checkpoint, zero stale GPU tensors!)
    hdr_fidelity_check = []
    if hdr_pt_path and Path(hdr_pt_path).exists():
        engine.workspace.clear()
        gc.collect()
        torch.cuda.empty_cache()
        sc_fl = engine.load_scene(hdr_pt_path, width=1280, height=720, trust_checkpoint=trust_checkpoint)
        if hdr_colmap_dir and Path(hdr_colmap_dir).exists():
            cams_fl = read_colmap_cameras(hdr_colmap_dir, data_factor=2)
            cam_fl = cams_fl[0].resized(1280, 720) if cams_fl else sc_fl.default_camera
        else:
            cam_fl = sc_fl.default_camera
        sc_fl_v2 = v2["GaussianSceneData"](sc_fl.means, sc_fl.quats, sc_fl.scales, sc_fl.opacities, sc_fl.shs, sc_fl.sh_degree) if v2 else None
        cam_fl_v2 = v2["CameraSpec"](cam_fl.name, 1280, 720, cam_fl.fx, cam_fl.fy, cam_fl.cx, cam_fl.cy, cam_fl.world_to_cam) if v2 else None

        for lid, efl, pl_ref in [("canon_ef50_f18", 50.0, pl_v2_ef50), ("petzval_85_swirly", 85.0, pl_v2_petz)]:
            focus_d = engine.probe_depth(cam_fl, 0.5, 0.5, focal_mm=efl)
            s2mm = 2000.0 / max(focus_d, 0.1)
            m_dict: Dict[str, Dict] = {}
            ref_v2_cpu = None
            v2_ms = None

            if v2 is not None and sc_fl_v2 is not None and cam_fl_v2 is not None and pl_ref is not None:
                cfg_v2 = v2["PolyLensRenderConfig"](num_slabs=16, num_samples=64, linear_hdr=True, tonemap="aces", exposure=0.14)
                engine.workspace.clear()
                gc.collect()
                torch.cuda.empty_cache()
                for _ in range(3):
                    v2["render_polylens_cuda"](sc_fl_v2, cam_fl_v2, pl_ref, focus_d, s2mm, cfg_v2)
                torch.cuda.reset_peak_memory_stats(dev)
                tv2 = []
                ref_v2 = None
                for _ in range(12):
                    e0.record()
                    ref_v2, _ = v2["render_polylens_cuda"](sc_fl_v2, cam_fl_v2, pl_ref, focus_d, s2mm, cfg_v2)
                    e1.record()
                    torch.cuda.synchronize(dev)
                    tv2.append(float(e0.elapsed_time(e1)))
                v2_ms = float(np.median(tv2))
                v2_peak = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
                if ref_v2 is not None:
                    ref_v2_cpu = ref_v2.detach().cpu()
                    del ref_v2
                m_dict["polylens_v2"] = {
                    "cuda_ms": round(v2_ms, 2),
                    "fps": round(1000.0 / v2_ms, 1),
                    "speedup_vs_v2": 1.0,
                    "peak_vram_mb": round(v2_peak, 1),
                }

            for tier in ("cinema", "balanced", "eco"):
                engine.workspace.clear()
                gc.collect()
                torch.cuda.empty_cache()
                cfg = RenderConfig(lens_id=lid, tier=tier, focus_depth=focus_d, scene_to_mm=s2mm, exposure=0.14, focus_breathing=False)
                for _ in range(4):
                    engine.render(cam_fl, cfg, profile=False)
                torch.cuda.reset_peak_memory_stats(dev)
                ts = []
                img_last = None
                r = None
                for _ in range(15):
                    e0.record()
                    r = engine.render(cam_fl, cfg, profile=False)
                    e1.record()
                    torch.cuda.synchronize(dev)
                    ts.append(float(e0.elapsed_time(e1)))
                    img_last = r.image
                med_ms = float(np.median(ts))
                pk_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
                row_d: Dict[str, object] = {
                    "cuda_ms": round(med_ms, 2),
                    "fps": round(1000.0 / med_ms, 1),
                    "peak_vram_mb": round(pk_mb, 1),
                }
                if v2_ms is not None and ref_v2_cpu is not None and img_last is not None:
                    img_cpu = img_last.detach().cpu()
                    row_d["speedup_vs_v2"] = round(v2_ms / med_ms, 2)
                    row_d["psnr_vs_v2"] = round(compute_psnr(img_cpu, ref_v2_cpu), 2)
                    row_d["ssim_vs_v2"] = round(compute_ssim(img_cpu, ref_v2_cpu), 4)
                    del img_cpu
                m_dict[tier] = row_d
                del r, img_last
                gc.collect()
                torch.cuda.empty_cache()

            engine.workspace.clear()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            acc = ProgressiveAccumulator(engine, target_spp=128)
            cfg_e = RenderConfig(lens_id=lid, tier="eco", focus_depth=focus_d, scene_to_mm=s2mm, exposure=0.14, focus_breathing=False)
            e0.record()
            rp = None
            while not acc.converged:
                rp, _ = acc.step(cam_fl, cfg_e, profile=False)
            e1.record()
            torch.cuda.synchronize(dev)
            tot_p = float(e0.elapsed_time(e1))
            pk_p = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
            row_p: Dict[str, object] = {
                "cuda_ms": round(tot_p, 2),
                "fps": round(1000.0 / tot_p, 1),
                "peak_vram_mb": round(pk_p, 1),
            }
            if v2_ms is not None and ref_v2_cpu is not None and rp is not None:
                rp_cpu = rp.image.detach().cpu()
                row_p["speedup_vs_v2"] = round(v2_ms / tot_p, 2)
                row_p["psnr_vs_v2"] = round(compute_psnr(rp_cpu, ref_v2_cpu), 2)
                row_p["ssim_vs_v2"] = round(compute_ssim(rp_cpu, ref_v2_cpu), 4)
                del rp_cpu
            m_dict["eco_progressive_128"] = row_p
            del acc, rp, ref_v2_cpu
            engine.workspace.clear()
            gc.collect()
            torch.cuda.empty_cache()

            hdr_fidelity_check.append({
                "scene": sc_fl.name,
                "num_gaussians": int(sc_fl.num_gaussians),
                "resolution": "720p",
                "lens_id": lid,
                "methods": m_dict,
            })
            print(
                f"[HDR {sc_fl.name} {lid:17s}] cin={m_dict['cinema']['cuda_ms']:.2f}ms ({m_dict['cinema']['peak_vram_mb']:.0f}MiB) | "
                f"bal={m_dict['balanced']['cuda_ms']:.2f}ms ({m_dict['balanced']['peak_vram_mb']:.0f}MiB) | "
                f"eco={m_dict['eco']['cuda_ms']:.2f}ms ({m_dict['eco']['peak_vram_mb']:.0f}MiB) | "
                f"eco+prog={tot_p:.2f}ms (peak={pk_p:.0f}MiB)"
            )

        del sc_fl, sc_fl_v2
        engine.scene = None
        engine._last_slab_key = None
        engine._last_slab_meta = None
        engine.workspace.clear()
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "measured_gpu": props.name,
            "measured_vram_gb": round(float(props.total_memory) / (1024.0 ** 3), 1),
            "host_variant_note": "Measured on RTX 4090 48GB (44.4 GiB) host variant; roofline baseline uses standard RTX 4090 82.6 TFLOPS / 1008 GB/s reference specs.",
            "torch_version": torch.__version__,
            "cuda_version": str(torch.version.cuda),
        },
        "measurement_protocol": {
            "timing_boundary": "Outer CUDA events wrap full engine.render() / ProgressiveAccumulator calls identically for both OpenLensGS and PolyLens-v2.",
            "vram_metric": "Independent torch.cuda.max_memory_allocated() in MiB per tier after workspace.clear() + empty_cache() + reset_peak_memory_stats(). Excludes ~300-500 MiB CUDA context overhead.",
        },
        "roofline_model": {
            "classification": "Uncalibrated Analytical Roofline Estimates (NOT physical consumer card measurements).",
            "v3_formula": "setup_ms + (proj_ms + raster_ms + mip_ms) * (1008 / BW_gpu) + integrate_ms * (0.65 * (1008 / BW_gpu) + 0.35 * (82.6 / TFLOPS_gpu))",
            "v2_formula": "v2_ms * (0.35 * (1008 / BW_gpu) + 0.65 * (0.50 * (1008 / BW_gpu) + 0.50 * (82.6 / TFLOPS_gpu)))",
            "gpu_specs": GPU_ROOFLINE_SPECS,
        },
        "scaling_matrix": scaling_matrix,
        "hdr_fidelity_check": hdr_fidelity_check,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenLensGS Portable Speed, Peak VRAM & Roofline Benchmark")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default=str(ROOT / "benchmarks" / "results"))
    parser.add_argument("--ply", default=os.environ.get("OPENLENS_BENCH_PLY", ""), help="Optional real 3DGS .ply scene (defaults to built-in procedural bench)")
    parser.add_argument("--hdr-pt", default=os.environ.get("OPENLENS_HDR_PT", ""), help="Optional Linear HDR .pt scene for fidelity cross-check")
    parser.add_argument("--hdr-colmap", default=os.environ.get("OPENLENS_HDR_COLMAP", ""), help="Optional COLMAP dir for HDR scene")
    parser.add_argument("--polylens-v2-root", default=os.environ.get("OPENLENS_V2_ROOT", ""), help="Optional PolyLens-v2 repo root for parity comparison")
    parser.add_argument("--lens-gs-root", default=os.environ.get("OPENLENS_LENS_GS_ROOT", ""), help="Optional companion lens_gs root for PolyLens-v2")
    parser.add_argument("--trust-checkpoint", action="store_true", help="Opt-in to allow legacy pickle .pt checkpoints (weights_only=False); default is strict weights_only=True")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate MD & PNG offline from existing JSON (zero external/GPU imports)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "lowend_gpu_benchmark.json"
    md_path = out_dir / "LOWEND_GPU_BENCHMARK.md"
    png_path = out_dir / "fig_openlens_speed_vram_roofline.png"

    if args.replot_only and json_path.exists():
        res = json.loads(json_path.read_text())
    else:
        res = run_benchmark(
            device_str=args.device,
            ply_path=args.ply or None,
            hdr_pt_path=args.hdr_pt or None,
            hdr_colmap_dir=args.hdr_colmap or None,
            v2_root=args.polylens_v2_root or None,
            lens_gs_root=args.lens_gs_root or None,
            trust_checkpoint=bool(args.trust_checkpoint),
        )
        json_path.write_text(json.dumps(res, indent=2))

    write_markdown_report(res, md_path)
    make_summary_figure(res, png_path)
    print(f"\nSaved benchmark deliverables:\n  JSON: {json_path}\n  MD:   {md_path}\n  PNG:  {png_path}")


if __name__ == "__main__":
    main()
