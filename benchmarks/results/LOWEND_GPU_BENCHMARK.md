# OpenLensGS Acceleration, Peak VRAM & Analytical Roofline Benchmark

> **Host GPU (Directly Measured)**: `NVIDIA GeForce RTX 4090` (**44.4 GiB / 48 GB variant**, PyTorch `2.13.0+cu130`, CUDA `13.0`)  
> **Timing Scope**: Outer CUDA events wrap the **entire** `render()` call (and full `ProgressiveAccumulator` loop including `lerp_` + tone-mapping) identically for both `OpenLensGS` and `PolyLens-v2`.  
> **VRAM Scope**: `Peak VRAM (MiB)` is independent `torch.cuda.max_memory_allocated()` per tier (excluding ~300–500 MiB CUDA driver/context overhead).  
> **Consumer GPU Columns (`RTX 3060`, `RTX 4060`, `RTX 3050 Laptop 6GB`)**: **Uncalibrated Analytical Roofline Estimates** derived from measured RTX 4090 per-stage timings using official NVIDIA specs (including corrected `144 GB/s` 96-bit bandwidth for RTX 3050 Laptop 6GB) — NOT physical measurements on those cards.

## 1. Scaling Matrix (`720p` & `1080p`, Invariant Camera & Focus Across Gaussian Counts)

| Config | Method | RTX 4090 E2E ms ↓ | RTX 4090 FPS ↑ | Speedup vs v2 | Stage (Setup/Proj/Rast/Mip/Int ms) | Peak VRAM (MiB) | PSNR vs v2 ↑ | SSIM vs v2 ↑ | RTX 3060 (Est.) | RTX 4060 (Est.) | RTX 3050 6GB (Est.) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 720p / 100k GS | **PolyLens-v2 (16 slabs, 64spp)** | 14.24 | **70.2** | **1.00×** | `—` | 740 | ∞ (Ref) | 1.0000 | 18 FPS | 16 FPS | 8 FPS |
| 720p / 100k GS | **OpenLens Cinema (16 slabs, 64spp)** | 5.57 | **179.6** | **2.56×** | `0.09/0.28/0.93/1.37/2.96` | 855 | 48.81 dB | 0.9990 | 52 FPS | 45 FPS | 23 FPS |
| 720p / 100k GS | **OpenLens Balanced (4+8 slabs, 24spp)** | 1.99 | **503.0** | **7.16×** | `0.09/0.28/0.53/0.39/0.76` | 313 | 41.88 dB | 0.9947 | 152 FPS | 128 FPS | 66 FPS |
| 720p / 100k GS | **OpenLens Eco (3+7 slabs, 16spp)** | 1.47 | **680.8** | **9.70×** | `0.09/0.28/0.44/0.25/0.48` | 237 | 38.34 dB | 0.9914 | 210 FPS | 174 FPS | 91 FPS |
| 720p / 100k GS | **OpenLens Eco+Prog (128spp total)** | 7.94 | **125.9** | **1.79×** | `step0 3.45 + 7×0.62` | 258 | 43.25 dB | 0.9961 | 43 FPS | 40 FPS | 20 FPS |
| 1080p / 100k GS | **PolyLens-v2 (16 slabs, 64spp)** | 32.65 | **30.6** | **1.00×** | `—` | 1389 | ∞ (Ref) | 1.0000 | 8 FPS | 7 FPS | 4 FPS |
| 1080p / 100k GS | **OpenLens Cinema (16 slabs, 64spp)** | 11.94 | **83.8** | **2.73×** | `0.10/0.28/1.61/2.56/7.48` | 1585 | 49.14 dB | 0.9990 | 23 FPS | 20 FPS | 10 FPS |
| 1080p / 100k GS | **OpenLens Balanced (4+8 slabs, 24spp)** | 3.65 | **273.8** | **8.94×** | `0.10/0.28/0.76/0.85/1.73` | 582 | 42.60 dB | 0.9952 | 80 FPS | 69 FPS | 35 FPS |
| 1080p / 100k GS | **OpenLens Eco (3+7 slabs, 16spp)** | 2.51 | **397.9** | **12.99×** | `0.09/0.28/0.60/0.56/1.05` | 449 | 38.82 dB | 0.9925 | 119 FPS | 100 FPS | 52 FPS |
| 1080p / 100k GS | **OpenLens Eco+Prog (128spp total)** | 14.02 | **71.3** | **2.33×** | `step0 4.63 + 7×1.31` | 497 | 44.67 dB | 0.9973 | 22 FPS | 20 FPS | 10 FPS |
| 720p / 500k GS | **PolyLens-v2 (16 slabs, 64spp)** | 14.52 | **68.9** | **1.00×** | `—` | 855 | ∞ (Ref) | 1.0000 | 17 FPS | 16 FPS | 8 FPS |
| 720p / 500k GS | **OpenLens Cinema (16 slabs, 64spp)** | 6.07 | **164.8** | **2.39×** | `0.09/0.44/1.07/1.36/3.13` | 1000 | 47.47 dB | 0.9987 | 48 FPS | 41 FPS | 21 FPS |
| 720p / 500k GS | **OpenLens Balanced (4+8 slabs, 24spp)** | 2.48 | **402.6** | **5.85×** | `0.09/0.44/0.81/0.39/0.79` | 444 | 39.82 dB | 0.9915 | 126 FPS | 104 FPS | 54 FPS |
| 720p / 500k GS | **OpenLens Eco (3+7 slabs, 16spp)** | 1.92 | **521.1** | **7.57×** | `0.09/0.42/0.71/0.24/0.50` | 361 | 36.51 dB | 0.9854 | 167 FPS | 136 FPS | 71 FPS |
| 720p / 500k GS | **OpenLens Eco+Prog (128spp total)** | 7.93 | **126.1** | **1.83×** | `step0 3.33 + 7×0.63` | 381 | 40.85 dB | 0.9920 | 40 FPS | 37 FPS | 19 FPS |
| 1080p / 500k GS | **PolyLens-v2 (16 slabs, 64spp)** | 32.53 | **30.7** | **1.00×** | `—` | 1479 | ∞ (Ref) | 1.0000 | 8 FPS | 7 FPS | 4 FPS |
| 1080p / 500k GS | **OpenLens Cinema (16 slabs, 64spp)** | 12.64 | **79.1** | **2.57×** | `0.09/0.42/1.80/2.57/7.77` | 1715 | 47.60 dB | 0.9986 | 22 FPS | 19 FPS | 10 FPS |
| 1080p / 500k GS | **OpenLens Balanced (4+8 slabs, 24spp)** | 4.08 | **245.0** | **7.97×** | `0.10/0.43/0.94/0.84/1.80` | 705 | 40.39 dB | 0.9911 | 73 FPS | 62 FPS | 32 FPS |
| 1080p / 500k GS | **OpenLens Eco (3+7 slabs, 16spp)** | 2.90 | **344.8** | **11.22×** | `0.09/0.42/0.76/0.55/1.10` | 569 | 37.16 dB | 0.9877 | 106 FPS | 88 FPS | 46 FPS |
| 1080p / 500k GS | **OpenLens Eco+Prog (128spp total)** | 14.55 | **68.7** | **2.24×** | `step0 4.76 + 7×1.37` | 617 | 42.47 dB | 0.9948 | 20 FPS | 19 FPS | 10 FPS |
| 720p / 1000k GS | **PolyLens-v2 (16 slabs, 64spp)** | 15.13 | **66.1** | **1.00×** | `—` | 969 | ∞ (Ref) | 1.0000 | 16 FPS | 15 FPS | 8 FPS |
| 720p / 1000k GS | **OpenLens Cinema (16 slabs, 64spp)** | 6.71 | **148.9** | **2.25×** | `0.09/0.67/1.38/1.37/3.22` | 1176 | 46.97 dB | 0.9985 | 44 FPS | 37 FPS | 19 FPS |
| 720p / 1000k GS | **OpenLens Balanced (4+8 slabs, 24spp)** | 3.29 | **304.2** | **4.60×** | `0.09/0.68/1.33/0.40/0.81` | 613 | 39.41 dB | 0.9907 | 98 FPS | 80 FPS | 42 FPS |
| 720p / 1000k GS | **OpenLens Eco (3+7 slabs, 16spp)** | 2.62 | **382.4** | **5.78×** | `0.09/0.65/1.16/0.25/0.51` | 526 | 36.06 dB | 0.9840 | 126 FPS | 101 FPS | 53 FPS |
| 720p / 1000k GS | **OpenLens Eco+Prog (128spp total)** | 8.82 | **113.4** | **1.72×** | `step0 4.13 + 7×0.64` | 546 | 40.48 dB | 0.9910 | 37 FPS | 33 FPS | 17 FPS |
| 1080p / 1000k GS | **PolyLens-v2 (16 slabs, 64spp)** | 34.58 | **28.9** | **1.00×** | `—` | 1593 | ∞ (Ref) | 1.0000 | 7 FPS | 7 FPS | 3 FPS |
| 1080p / 1000k GS | **OpenLens Cinema (16 slabs, 64spp)** | 14.27 | **70.1** | **2.42×** | `0.10/0.66/2.03/2.55/8.99` | 1887 | 46.27 dB | 0.9980 | 19 FPS | 17 FPS | 9 FPS |
| 1080p / 1000k GS | **OpenLens Balanced (4+8 slabs, 24spp)** | 4.72 | **211.8** | **7.33×** | `0.09/0.67/1.29/0.84/1.85` | 874 | 39.83 dB | 0.9896 | 64 FPS | 54 FPS | 28 FPS |
| 1080p / 1000k GS | **OpenLens Eco (3+7 slabs, 16spp)** | 3.56 | **281.1** | **9.72×** | `0.09/0.65/1.17/0.55/1.13` | 734 | 36.69 dB | 0.9863 | 88 FPS | 73 FPS | 38 FPS |
| 1080p / 1000k GS | **OpenLens Eco+Prog (128spp total)** | 15.01 | **66.6** | **2.30×** | `step0 5.04 + 7×1.39` | 782 | 41.93 dB | 0.9939 | 19 FPS | 18 FPS | 9 FPS |

## 2. Linear HDR Fidelity Cross-Check (720p, Independent Peak VRAM per Tier)

| Lens | Method | RTX 4090 E2E ms ↓ | RTX 4090 FPS ↑ | Speedup vs v2 | Peak VRAM (MiB) | PSNR vs v2 (S=64) ↑ | SSIM vs v2 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `canon_ef50_f18` | **PolyLens-v2 (Ref)** | 14.83 | **67.4** | **1.00×** | 1042 | ∞ (Ref) | 1.0000 |
| `canon_ef50_f18` | **OpenLens Cinema** | 9.13 | **109.6** | **1.63×** | 1200 | 52.18 dB | 0.9994 |
| `canon_ef50_f18` | **OpenLens Balanced** | 3.60 | **278.1** | **4.13×** | 655 | 44.10 dB | 0.9967 |
| `canon_ef50_f18` | **OpenLens Eco** | 2.81 | **356.3** | **5.28×** | 578 | 40.18 dB | 0.9956 |
| `canon_ef50_f18` | **OpenLens Eco+Prog (128spp)** | 11.02 | **90.7** | **1.35×** | 620 | 44.65 dB | 0.9974 |
| `petzval_85_swirly` | **PolyLens-v2 (Ref)** | 17.34 | **57.7** | **1.00×** | 1053 | ∞ (Ref) | 1.0000 |
| `petzval_85_swirly` | **OpenLens Cinema** | 13.77 | **72.6** | **1.26×** | 1203 | 46.35 dB | 0.9979 |
| `petzval_85_swirly` | **OpenLens Balanced** | 3.68 | **272.0** | **4.72×** | 658 | 41.81 dB | 0.9940 |
| `petzval_85_swirly` | **OpenLens Eco** | 2.79 | **358.6** | **6.22×** | 580 | 38.80 dB | 0.9902 |
| `petzval_85_swirly` | **OpenLens Eco+Prog (128spp)** | 11.56 | **86.5** | **1.50×** | 623 | 44.38 dB | 0.9968 |

## 3. Analytical Roofline Model Disclosure (Uncalibrated Estimates)
- **OpenLensGS (`v3`)**: $t_{\text{est}} = t_{\text{setup}} + (t_{\text{proj}} + t_{\text{rast}} + t_{\text{mip}})\cdot B + t_{\text{int}}\cdot(0.65 B + 0.35 C)$, where $B = 1008 / \text{BW}_{\text{target}}$ and $C = 82.6 / \text{TFLOPS}_{\text{target}}$.
- **PolyLens-v2 (`v2`)**: $t_{\text{est}} = t_{v2}\cdot[0.35 B + 0.65(0.50 B + 0.50 C)]$ (heuristic split reflecting ~65% compute-heavy polynomial integration and ~35% raster/mip overhead).
- **Reference Specs Used**: RTX 4090 reference compute/BW (`82.6 TFLOPS`, `1008 GB/s`; measured on 48GB host variant), RTX 3060 12GB (`12.7 TFLOPS`, `360 GB/s`), RTX 4060 8GB (`15.1 TFLOPS`, `272 GB/s`), RTX 3050 Laptop 6GB (`7.0 TFLOPS`, **`144 GB/s`** 96-bit GDDR6).
- These projections are uncalibrated analytical estimates (not physical consumer card measurements); actual laptop FPS varies with TGP limits and driver overhead.
