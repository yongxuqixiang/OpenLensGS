<div align="center">

# OpenLensGS

**Real-Time Multi-Element Physical Camera Lens Simulator & Darkroom Studio for 3D Gaussian Splatting**

*Load standard 3DGS `.ply` or linear HDR `.pt` scenes with zero scene refitting. Switch live across 8 optical lens presets (prescription-fitted, empirically RAW-calibrated, and stylized physical simulations). Measured `70–681 FPS` across `Cinema / Balanced / Eco` on RTX 4090.*

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20FastPolyLens--v3-ee4c2c.svg)](openlens_gs/)
[![Live WebGL2 Demo](https://img.shields.io/badge/Live%20Demo-WebGL2%20Browser-059669.svg)](https://yongxuqixiang.github.io/OpenLensGS/)

[English](README.md) · [简体中文](README_CN.md) · [**▶ Try Live in Browser (WebGL2, Zero Install)**](https://yongxuqixiang.github.io/OpenLensGS/)

> **New — Zero-Install Browser Edition ([`docs/`](docs/))**: Powered by **PlayCanvas Engine 2.25 (MIT)** + **SOG v2** (full `523k–1.0M` Gaussian scenes with dynamic **SH3**) + OpenLensGS **`FastPolyLens-v3`** ray-field LUTs. Switch all 8 physical camera lenses, click-to-focus, drag the `Pinhole / 2.5D / True 3D` split curtain, and **drop local `.sog` / `.ply` / `.splat` files** directly on your GPU — 100% client-side, zero server!

<br/>

<img src="assets/hero1_lens_carousel.gif" width="94%" alt="OpenLensGS 5-Panel Optical Preset Carousel"/>

<sub>Same HDR 3DGS scene rendered live with zero scene refitting (exact rendered focal length and f-number shown on each panel): <b>Pinhole 3DGS (50mm, Inf. DoF)</b> → <b>Canon 50mm RAW-Cal (50mm f/2.5)</b> → <b>Petzval-Style Swirly (85mm f/1.8)</b> → <b>Trioplan-Style Bubble (100mm f/2.8)</b> → <b>Cooke-Style 2× Anamorphic (50mm f/1.6)</b>.</sub>

</div>

---

## Why OpenLensGS?

Standard 3D Gaussian Splatting viewers render with an idealized pinhole camera—or apply a single-layer 2.5D depth-of-field post-process blur, which struggles at foreground occlusion boundaries because a single depth buffer cannot see background geometry behind partially occluded foreground edges.

**OpenLensGS** replaces pinhole projection with a **fused CUDA multi-element optical engine (`FastPolyLens-v3`)** that runs directly on **standard pre-trained 3DGS `.ply` exports and linear HDR `.pt` scenes** (see the [Compatibility Matrix](#scene-format-compatibility-matrix) below):

- **True 3D Multi-Aperture Partial Occlusion**: Integrates rays across depth-stratified slabs so strongly defocused foreground geometry softens naturally and reveals background detail behind it, reducing the hard occlusion borders and halo bleeding typical of single-layer 2.5D depth-blur filters.
- **8 Bundled Optical Presets (Zero Scene Refitting)**: Includes **3 optical-patent prescription-fitted lenses** (`Canon EF 50mm f/1.8`, `Canon EF 85mm f/1.8 USM`, `Canon EF 100mm f/2.8 Macro`), **1 empirical 5th-order profile calibrated on a Canon EOS 6D Mark II + EF 50mm f/1.2L 14-bit `.CR2` RAW focal stack**, and **4 stylized physical optical simulations** (`Petzval-Style Swirly`, `Trioplan-Style Bubble`, focus-compensated `Cooke-Style 2× Anamorphic`, and `Canon RF 35mm-Style Macro`)—with continuous **aperture (`f/1.2–f/16`)**, **focal length (`24–200 mm` with focus breathing)**, and **polygonal iris blades (`Circular / 5 / 6 / 7 / 9`)**.
- **Scoped Acceleration & Tiered VRAM (`Eco / Balanced / Cinema`)**: Measured against `PolyLens-v2` (16 slabs, 64 spp) on RTX 4090 (`garden` `.ply`): **`5.8×–13.0×`** faster in `Eco` (`10 slabs, 16 spp`, `237–734 MiB` peak PyTorch VRAM), **`4.6×–8.9×`** faster in `Balanced` (`12 slabs, 24 spp`, `313–874 MiB`), and **`2.25×–2.73×`** faster in `Cinema` (`16 slabs, 64 spp`, `855–1887 MiB`; `1.26×–1.63×` on linear HDR `flower`), plus **zero-rerasterize progressive accumulation** (`16 → 128 spp`, `0.62–1.39 ms/sub-frame`).
- **Darkroom Web Studio (`openlens-studio`)**: Localhost-first secure web darkroom with per-session WebSocket scene isolation, binary WebSocket streaming (`3.41–5.01 ms` server-side render + JPEG encode at 540p/720p `Eco`/`Balanced`, raw JSON in [assets/studio_latency.json](assets/studio_latency.json)), click-to-focus depth probe (`384px` depth map + 5×5 median), 2-of-3 live split-curtain compare (`Pinhole` / `2.5D Depth-Blur` / `OpenLensGS 3D`), offline `--demo` synthetic scene mode, and configurable `15–60 FPS` H.264 MP4 keyframe reel export.

---

## Visual Highlights

### 1. Foreground Occlusion Defocus Stress Test: Fair 2.5D Depth-Blur vs. OpenLensGS True 3D

<div align="center">
<img src="assets/hero2_3d_vs_25d_battle.gif" width="90%" alt="64-spp 96px 2.5D Depth-Blur vs OpenLensGS True 3D Split Curtain"/>
<br/>
<img src="assets/hero2_3d_vs_25d_battle.png" width="94%" alt="64-spp 96px 2.5D Depth-Blur vs OpenLensGS True 3D with 4.0x Linear Crop"/>
</div>

> **Protocol & Disclosure**: Rendered on the full ~5.0M-Gaussian Mip-NeRF 360 `garden` `.ply` (`960×540`, `Canon EF 50mm f/1.8`, **identical focus depth** set on the background foliage; note this 5M scene is separate from the 100k–1M scaling benchmark below). Both methods use **64 samples per pixel**: the 2.5D baseline uses a 64-sample Vogel disk with a `96 px` max blur radius and foreground-aware gather weighting, while **OpenLensGS** renders `Cinema (64 spp)` across depth-stratified slabs. The **`4.0×` linear crop** (`240×135 px` of `960×540 px`) is automatically centered on the peak `|3D − 2.5D|` foreground-edge region to highlight partial-occlusion behavior. Even with a 64-sample / 96 px gather radius, single-layer 2.5D post-processing leaves visible dark fringing and edge discontinuities around the blurred palm leaves and tabletop, whereas depth-stratified 3D aperture integration transitions smoothly into the background foliage.

### 2. Continuous Focus-Pull, Focal Zoom & Standard `.PLY` Interoperability

<div align="center">
<img src="assets/hero3_focus_rack_and_zoom.gif" width="90%" alt="Real DSLR HDR Focus Rack and Standard 3DGS-DR SH3 PLY"/>
</div>

> **Showcase Reel**: A `1280×720`, **`30 FPS`** (`900 frames`, `30.0 s`, H.264) compiled showcase video is included at [assets/openlens_gs_showcase.mp4](assets/openlens_gs_showcase.mp4). Both Darkroom Studio and `scripts/export_reel.py` support configurable `15–60 FPS` MP4 exports.

---

## Prerequisites & Quickstart

### System Requirements
- **Python**: `>= 3.10`
- **GPU & CUDA Build Toolchain**: NVIDIA CUDA-capable GPU, matching **CUDA Toolkit (`nvcc`)**, **`ninja`**, and a C++17/20 compiler on `PATH` (required to JIT-compile the fused `FastPolyLens-v3` CUDA extension on first run).
- **Core Packages**: `torch>=2.6.0` (CUDA build) and **`gsplat>=1.5.3`** (with dynamic runtime signature inspection across `gsplat 1.5.x` 8-tuple `fully_fused_projection` / `isect_tiles` and `gsplat_3dgut` 9-tuple APIs).

### 3-Command Quickstart (Works 100% Offline with `--demo`)

```bash
# 1. Clone & install with Darkroom Studio
git clone https://github.com/yongxuqixiang/OpenLensGS.git && cd OpenLensGS
pip install -e ".[studio]"

# 2. Launch Darkroom Web Studio immediately with the built-in offline procedural bokeh scene:
openlens-studio --demo --port 7860

# Or load a local standard 3DGS .ply file (binds safely to 127.0.0.1 by default):
openlens-studio --ply /path/to/point_cloud.ply --port 7860
```

> **Security Defaults (`openlens-studio`)**:
> - Binds to **`127.0.0.1`** (localhost) by default and enforces strict `scheme://host:port` `Origin` validation on both WebSocket upgrades and all mutating HTTP `POST` endpoints (`/api/scene`, `/api/preview_spline`, `/api/export`).
> - Runtime filesystem loading of arbitrary paths is **disabled by default**; pass `--allow-dir /path/to/scenes` (repeatable) to explicitly allowlist scene directories (symlinks resolving outside allowed roots are rejected at both discovery and load time), and pass `--token <SECRET>` (or `OPENLENS_STUDIO_TOKEN`) if binding to a non-localhost interface.
> - Each WebSocket client maintains an **isolated per-session scene & progressive accumulator**, and background MP4 exports are serialized and queue-bounded with immutable scene snapshots so concurrent sessions cannot cross-contaminate frames or exports.
> - `.pt` checkpoints are loaded with **`torch.load(..., weights_only=True)`** by default; pass `--trust-checkpoint` only for trusted legacy checkpoints containing custom pickled objects.

### Offline CLI Rendering & Configurable-FPS MP4 Export

```bash
# Render a single frame with Petzval-Style 85mm f/1.8
openlens-render --ply scene.ply --lens petzval_85_swirly --f-number 1.8 --tier cinema --out petzval.png

# Export an H.264 focus-rack, dolly-zoom, split-wipe, or lens-carousel MP4 reel (15–60 FPS; --demo works offline)
python scripts/export_reel.py --ply scene.ply --preset focus_rack --lens cooke_anamorphic_2x --fps 60 --res 1280x720 --out reel.mp4
python scripts/export_reel.py --demo --preset lens_carousel --fps 30 --res 960x540 --out demo_reel.mp4
```

### Minimal Python API

```python
from openlens_gs import OpenLensEngine, RenderConfig

engine = OpenLensEngine(device="cuda")
scene = engine.load_scene("/path/to/point_cloud.ply", width=1280, height=720)

cfg = RenderConfig(
    lens_id="canon_50mm_f14_raw_cal",
    f_number=2.5,
    focal_mm=50.0,
    focus_depth=scene.default_focus_depth,
    iris_blades=7,
    tier="balanced",  # "eco" (10 slabs, 16 spp) | "balanced" (12 slabs, 24 spp) | "cinema" (16 slabs, 64 spp)
)
res = engine.render(scene.default_camera, cfg, profile=True)
print(f"{res.stats['fps']:.1f} FPS ({res.stats['cuda_ms']:.2f} ms), Active VRAM={res.stats['active_vram_mb']:.0f} MiB")
```

---

## Scene Format Compatibility Matrix

| Format / Source | Support Level | Behavior & Notes |
|---|---|---|
| **Standard 3DGS `.ply`** (Inria 3DGS, `gsplat`, Nerfstudio, PostShot, SuperSplat, `3DGS-DR`) | **Full** | Reads `x,y,z`, `f_dc_0..2`, `f_rest_*` (SH0–SH3), `scale_0..2` (log-scale), `rot_0..3` (quaternions), and logit `opacity` (pass `linear_opacity=True` in `load_ply_scene` for pre-activated `[0,1]` opacities). |
| **Higher-Order SH `.ply` (SH4+)** | **Partial (Truncated)** | Cleanly truncates to SH3 (15 rest bands) with a `RuntimeWarning` for CUDA SH evaluation. |
| **2DGS Surfel `.ply` (`scale_0..1`)** | **Approximate** | Approximates 2D surfels as thin 3D disks (`scale_2 = 0.05 * min(s0, s1)`); does not replicate native 2DGS ray-splat intersection. |
| **Colored Point Cloud `.ply` (`red, green, blue`)** | **Basic** | Loaded as SH0 splats with auto-estimated scale and opacity. |
| **Deferred-Shading-Only `.ply`** (e.g., standalone `Ref-GS` dumps without baked `f_dc_*` / RGB) | **Geometry Only** | Geometry loads cleanly, but missing baked SH/RGB channels default to zero (black); standalone albedo/roughness deferred shaders are not evaluated. |
| **PyTorch `.pt` Checkpoints** (linear HDR / `gsplat`) | **Full (Safe Default)** | Loaded with `weights_only=True` by default; pass `trust_checkpoint=True` / `--trust-checkpoint` only for locally trusted legacy pickle checkpoints. |

---

## Speed, Peak VRAM & Analytical Roofline Benchmarks

> **Measurement Methodology & Disclosures**:
> - **Host GPU (Directly Measured)**: `NVIDIA GeForce RTX 4090` (**44.4 GiB / 48 GB variant**), PyTorch `2.13.0+cu130`, CUDA `13.0`.
> - **Symmetric Outer Timing**: Outer CUDA events wrap the **entire** `render()` call (and full `ProgressiveAccumulator` loop including `lerp_` and tone-mapping) identically for both `OpenLensGS` and `PolyLens-v2` (`benchmarks/results/lowend_gpu_benchmark.json`).
> - **Independent Peak VRAM**: Reported in `MiB` via isolated per-tier `torch.cuda.max_memory_allocated()`, excluding ~300–500 MiB of base CUDA driver/context overhead.
> - **PSNR / SSIM Reference**: Measured against `PolyLens-v2 (16 slabs, 64 spp)` as a **renderer-to-renderer consistency metric** (with ACES tone-mapping on HDR scenes), not physical ground-truth camera error.
> - **Consumer GPU Columns (`RTX 3060`, `RTX 4060`, `RTX 3050 Laptop 6GB`)**: **Uncalibrated Analytical Roofline Estimates** derived from measured per-stage RTX 4090 timings and official hardware bandwidth/TFLOPS specs (including corrected **`144 GB/s`** 96-bit GDDR6 bandwidth for RTX 3050 Laptop 6GB)—**NOT physical measurements on those cards**. Actual laptop FPS varies with TGP power limits and driver overhead.

<div align="center">
<img src="benchmarks/results/fig_openlens_speed_vram_roofline.png" width="94%" alt="OpenLensGS Outer E2E Speed, Independent Peak VRAM, and Uncalibrated Roofline Estimates"/>
</div>

### 1. Scaling Matrix (`garden` `.ply`, `Canon EF 50mm f/1.8`, Invariant Camera & Focus Across Counts)

| Config | Tier / Method | RTX 4090 E2E ms ↓ | RTX 4090 FPS ↑ | Speedup vs v2 | Peak VRAM (MiB) ↓ | PSNR vs v2 ↑ | SSIM ↑ | RTX 3060 *(Est.)* | RTX 4060 *(Est.)* | RTX 3050 6GB *(Est.)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **720p / 100k GS** | PolyLens-v2 (16 slabs, 64 spp) | 14.24 | 70.2 | 1.00× | 740 | ∞ | 1.0000 | 18 FPS | 16 FPS | 8 FPS |
| **720p / 100k GS** | **OpenLens Eco** (10 slabs, 16 spp) | **1.47** | **680.8** | **9.70×** | **237** | 38.34 dB | 0.9914 | 210 FPS | 174 FPS | 91 FPS |
| **720p / 100k GS** | **OpenLens Balanced** (12 slabs, 24 spp) | **1.99** | **503.0** | **7.16×** | **313** | **41.88 dB** | **0.9947** | 152 FPS | 128 FPS | 66 FPS |
| **720p / 100k GS** | OpenLens Eco+Prog (128 spp total) | 7.94 | 125.9 | 1.79× | 258 | 43.25 dB | 0.9961 | 43 FPS | 40 FPS | 20 FPS |
| **720p / 100k GS** | OpenLens Cinema (16 slabs, 64 spp) | 5.57 | 179.6 | 2.56× | 855 | **48.81 dB** | **0.9990** | 52 FPS | 45 FPS | 23 FPS |
| **720p / 500k GS** | PolyLens-v2 (16 slabs, 64 spp) | 14.52 | 68.9 | 1.00× | 855 | ∞ | 1.0000 | 17 FPS | 16 FPS | 8 FPS |
| **720p / 500k GS** | **OpenLens Eco** (10 slabs, 16 spp) | **1.92** | **521.1** | **7.57×** | **361** | 36.51 dB | 0.9854 | 167 FPS | 136 FPS | 71 FPS |
| **720p / 500k GS** | **OpenLens Balanced** (12 slabs, 24 spp) | **2.48** | **402.6** | **5.85×** | **444** | **39.82 dB** | **0.9915** | 126 FPS | 104 FPS | 54 FPS |
| **720p / 500k GS** | OpenLens Cinema (16 slabs, 64 spp) | 6.07 | 164.8 | 2.39× | 1000 | **47.47 dB** | **0.9987** | 48 FPS | 41 FPS | 21 FPS |
| **1080p / 1M GS** | PolyLens-v2 (16 slabs, 64 spp) | 34.58 | 28.9 | 1.00× | 1593 | ∞ | 1.0000 | 7 FPS | 7 FPS | 3 FPS |
| **1080p / 1M GS** | **OpenLens Eco** (10 slabs, 16 spp) | **3.56** | **281.1** | **9.72×** | **734** | 36.69 dB | 0.9863 | 88 FPS | 73 FPS | 38 FPS |
| **1080p / 1M GS** | **OpenLens Balanced** (12 slabs, 24 spp) | **4.72** | **211.8** | **7.33×** | **874** | **39.83 dB** | **0.9896** | 64 FPS | 54 FPS | 28 FPS |
| **1080p / 1M GS** | OpenLens Eco+Prog (128 spp total) | 15.01 | 66.6 | 2.30× | 782 | **41.93 dB** | **0.9939** | 19 FPS | 18 FPS | 9 FPS |
| **1080p / 1M GS** | OpenLens Cinema (16 slabs, 64 spp) | 14.27 | 70.1 | 2.42× | 1887 | **46.27 dB** | **0.9980** | 19 FPS | 17 FPS | 9 FPS |

*Across all 6 `garden` configurations (`720p/1080p × 100k/500k/1M`, full table in [benchmarks/results/LOWEND_GPU_BENCHMARK.md](benchmarks/results/LOWEND_GPU_BENCHMARK.md)): `Eco` achieves `5.78×–12.99×` (`237–734 MiB`), `Balanced` `4.60×–8.94×` (`313–874 MiB`), `Eco+Prog (128 spp)` `1.72×–2.33×` (`258–782 MiB`), and `Cinema` `2.25×–2.73×` (`855–1887 MiB`). Note that `Cinema` peak PyTorch VRAM is higher than `PolyLens-v2` due to precomputed half4 mipmaps and LUT buffers.*

### 2. Linear HDR Fidelity & Studio Server-Side Latency

- **Linear HDR Renderer Consistency** (`flower`, `720p`, `317k GS` vs. `PolyLens-v2 S=64`, ACES tone-mapped):
  - `canon_ef50_f18`: `Cinema 9.13 ms` (`109.6 FPS`, `1.63×`, `1200 MiB`, `52.18 dB`) · `Balanced 3.60 ms` (`278.1 FPS`, `4.13×`, `655 MiB`, `44.10 dB`) · `Eco 2.81 ms` (`356.3 FPS`, `5.28×`, `578 MiB`, `40.18 dB`) · `Eco+Prog 128 spp 11.02 ms` (`90.7 FPS`, `1.35×`, `620 MiB peak`, `44.65 dB`).
  - `petzval_85_swirly`: `Cinema 13.77 ms` (`72.6 FPS`, `1.26×`, `1203 MiB`, `46.35 dB`) · `Balanced 3.68 ms` (`272.0 FPS`, `4.72×`, `658 MiB`, `41.81 dB`) · `Eco 2.79 ms` (`358.6 FPS`, `6.22×`, `580 MiB`, `38.80 dB`) · `Eco+Prog 128 spp 11.56 ms` (`86.5 FPS`, `1.50×`, `623 MiB peak`, `44.38 dB`).
- **Darkroom Studio Server-Side Render + JPEG Encode Latency** (RTX 4090 48GB, `Sponza`, `335k GS`, `Petzval-Style 85mm f/1.8`; raw JSON in [assets/studio_latency.json](assets/studio_latency.json), reproducible via `scripts/bench_studio_latency.py`; *server-side only—excludes network transport and browser decode/display*):
  - `960×540`: `Eco 3.41 ms` (`1.87 ms` CUDA + `1.22 ms` JPEG = `293.3 SRV FPS`, `146 MiB` active) · `Balanced 3.90 ms` (`256.4 SRV FPS`, `167 MiB`) · `Cinema 5.69 ms` (`175.7 SRV FPS`, `277 MiB`).
  - `1280×720`: `Eco 4.30 ms` (`2.02 ms` CUDA + `1.99 ms` JPEG = `232.6 SRV FPS`, `177 MiB` active) · `Balanced 5.01 ms` (`199.6 SRV FPS`, `206 MiB`) · `Cinema 7.98 ms` (`125.3 SRV FPS`, `387 MiB`).

---

## Bundled 8 Optical Presets (Honest Provenance)

| Preset ID | Display Name | Provenance Category | Optical Characteristics & Basis | Native EFL / Aperture |
|---|---|---|---|---|
| `canon_ef50_f18` | Canon EF 50mm f/1.8 | **Prescription-Fitted** | Double-Gauss neutral bokeh + mild cat's-eye (`ef50mm_f1.8.json` patent prescription) | 50 mm · f/1.8 |
| `canon_ef85_f18` | Canon EF 85mm f/1.8 USM | **Prescription-Fitted** | Portrait separation + natural mechanical corner cat's-eye (`ef85mm_f1.8.json` patent prescription) | 85 mm · f/1.8 |
| `canon_ef100_f28_macro` | Canon EF 100mm f/2.8 Macro | **Prescription-Fitted** | Flat-field telephoto compression & clean micro-contrast (`ef100mm_f2.8.json` patent prescription) | 100 mm · f/2.8 |
| `canon_50mm_f14_raw_cal` | Canon EF 50mm f/1.2L @ f/2.5 *(RAW-Calibrated)* | **Empirical Calibrated 5th-Order Profile** | Fitted natively at `f/2.5` (`stop_scale = 1.0`, preserving 100% of all calibrated 1st-, 3rd-, and 5th-order pupil terms & 3-stop barrel vignetting, with physical iris stop-down `f/2.5–f/16`) on a Canon EOS 6D Mark II + EF 50mm f/1.2L 14-bit `.CR2` RAW focal stack (held-out `PSNR 28.79 dB`, corner dot-array `NCC 0.9798`, `shift MAE 0.85 px`, `RI RMSE 0.0445` recorded in `fitted_presets.json`; preset ID kept for API compatibility) | 50 mm · f/2.5 |
| `petzval_85_swirly` | Petzval-Style 85mm f/1.8 | **Stylized Physical Simulation** | Synthetic 1840-style 4-element Petzval doublet Snell ray-traced prescription with strong field curvature & tangential swirl | 85 mm · f/1.8 |
| `trioplan_100_bubble` | Trioplan-Style 100mm f/2.8 | **Stylized Physical Simulation** | EF 100mm f/2.8 base + stylized 3rd-order over-corrected spherical rim caustics (soap-bubble rings) | 100 mm · f/2.8 |
| `cooke_anamorphic_2x` | Cooke-Style 2× Anamorphic 50mm | **Stylized Physical Simulation** | EF 50mm base + focus-compensated 2:1 horizontal pupil squeeze (preserving sharp in-focus center) + subtle horizontal blue streak | 50 mm · f/2.0 *(range to f/1.6)* |
| `canon_rf35_f18_macro` | Canon RF 35mm-Style f/1.8 | **Stylized Physical Simulation** | Full-frame Canon EF 35mm f/2.0 prescription (`ef35mm_f2.0.json`) pupil-scaled to `f/1.8` with axial LoCA | 35 mm · f/1.8 |

---

## How `FastPolyLens-v3` Works

1. **Persistent GPU Workspaces & Fused 2048-Bin CUDA Depth Histogram**: Replaces full-array `torch.quantile` depth sorting with a single-pass CUDA histogram kernel and reuses pre-allocated workspace buffers across frames.
2. **Precomputed Smooth Radial-Pupil Ray-Field LUT (`Nr=64`)**: Evaluates the 5th-order multi-element polynomial ray transfer when lens, focal length, aperture, or focus distance changes; the per-pixel integrator executes L1-cached linear FMA slab intersections and analytical polygonal/cat's-eye pupil clipping.
3. **Per-Tile Active-Slab `uint32_t` Bitmask (`__ffs`) + `S=1` Sharp-Tile Bypass**: Each `16×16` tile iterates only over non-empty dilated slabs, terminates early once transmittance falls below `1e-3`, and collapses to a single center ray on in-focus tiles.
4. **Adaptive Focus-Band Multi-Resolution Slabs**: In-focus slabs rasterize at native `1.0×` resolution while strongly defocused near/far slabs rasterize at `0.5×` resolution, substantially reducing rasterization fill-rate, mipmap cost, and VRAM in `Eco` and `Balanced` tiers.
5. **Zero-Rerasterize Progressive Accumulation**: Interactive camera motion renders at `Eco (16 spp)` or `Balanced (24 spp)`; when stationary, subsequent rotated sub-frames reuse cached depth slabs (`0.62–1.39 ms/sub-frame` measured across `720p–1080p` on RTX 4090) to refine smoothly up to `128 spp`.

---

## Verification & Testing

```bash
# Run offline unit tests (CUDA engine, scene loader, Studio security, binary WS & 60 FPS MP4 export)
python tests/run_all.py
```

---

## Technical Positioning & Acknowledgments

**OpenLensGS** is an open-source, real-time physical-lens rendering engine and interactive darkroom studio for existing 3D Gaussian Splatting scenes—designed for photographers, VFX artists, and 3DGS developers.

We gratefully acknowledge the foundational open-source projects and datasets that inspired or support parts of this ecosystem:
- [**3D Gaussian Splatting**](https://github.com/graphdeco-inria/gaussian-splatting) (Kerbl et al., SIGGRAPH 2023) & [**gsplat**](https://github.com/nerfstudio-project/gsplat) (Ye et al.) for differentiable Gaussian rasterization.
- [**Learning Lens Blur Fields**](https://github.com/estherlin/learning-lens-blur-fields) (Lin et al., IEEE TPAMI 2025, MIT) for releasing real smartphone and DSLR (Canon EOS 6D Mark II + EF 50mm f/1.2L 14-bit `.CR2` RAW) focal-stack datasets, from which our `canon_50mm_f14_raw_cal` empirical profile was calibrated.
- [**lenssimulator.photo**](https://lenssimulator.photo/) for inspiring the interactive darkroom virtual lens bag UX in 3D.
- [**3DGS-DR**](https://github.com/gapszju/3DGS-DR) (SIGGRAPH 2024) and **Mip-NeRF 360** for public benchmark scenes used to validate `.ply` interoperability and visual comparisons.

## License

Released under the [MIT License](LICENSE).
