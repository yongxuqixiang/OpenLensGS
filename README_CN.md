<div align="center">

# OpenLensGS

**面向 3D Gaussian Splatting 的实时多镜片物理相机镜头模拟器与暗房工作台**

*无需重新训练场景，直接加载标准 3DGS `.ply` 或线性 HDR `.pt` 场景，实时切换 8 个光学镜头预设（涵盖光学处方拟合、实拍 RAW 经验标定与风格化物理模拟）。RTX 4090 实测 `Cinema / Balanced / Eco` 三档达 `70–681 FPS`。*

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20FastPolyLens--v3-ee4c2c.svg)](openlens_gs/)
[![Live WebGL2 Demo](https://img.shields.io/badge/在线体验-WebGL2%20浏览器版-059669.svg)](https://yongxuqixiang.github.io/OpenLensGS/)

[English](README.md) · [简体中文](README_CN.md) · [**▶ 打开网页即玩（WebGL2 零安装）**](https://yongxuqixiang.github.io/OpenLensGS/)

> **新增 — 浏览器零安装在线版（[`docs/`](docs/)）**：基于 **PlayCanvas Engine 2.25（MIT）** + **SOG v2**（完整 `523k–1.0M` 高斯与动态 **SH3**）+ OpenLensGS **`FastPolyLens-v3`** 光线场 LUT。无需安装 Python 或 CUDA，直接在浏览器调用本地显卡实时切换 8 支物理镜头、点击对焦、拖动 `Pinhole / 2.5D / 真 3D` 分屏卷帘，并支持**直接拖入本地 `.sog` / `.ply` / `.splat` 文件**（100% 本地解析，绝不上传服务器）。

<br/>

<img src="assets/hero1_lens_carousel.gif" width="94%" alt="OpenLensGS 5 组光学预设实时切换演示"/>

<sub>同一 HDR 3DGS 场景零重训实时渲染（每幅画均标注实际渲染焦距与光圈）：<b>针孔 3DGS (50mm, 无限景深)</b> → <b>Canon 50mm 经验 RAW 标定 (50mm f/2.5)</b> → <b>Petzval 风格旋焦 (85mm f/1.8)</b> → <b>Trioplan 风格泡泡散景 (100mm f/2.8)</b> → <b>Cooke 风格 2× 变形宽银幕 (50mm f/1.6)</b>。</sub>

</div>

---

## 核心特性

标准 3DGS 查看器通常采用理想针孔相机，或叠加单层 2.5D 深度图后处理模糊——由于单层深度缓冲无法获取被前景遮挡的背景几何，在大光圈强前景虚化边缘容易产生硬边断裂与光晕渗色。

**OpenLensGS** 使用融合 CUDA 多镜片光学渲染引擎（`FastPolyLens-v3`），直接运行在**标准 3DGS `.ply` 导出文件与线性 HDR `.pt` 场景**上（完整格式支持见下方[场景格式兼容矩阵](#场景格式兼容矩阵)）：

- **真 3D 多孔径半透明遮挡散景**：沿深度分层光栅化并执行多光线孔径积分，使强失焦前景自然柔和虚化并透出后方背景几何，显著缓解单层 2.5D 深度模糊在遮挡边缘产生的光晕与硬边伪影。
- **8 个内置光学预设（零重训实时切换）**：按来源清晰分为三类——**3 支光学专利处方拟合镜头**（`Canon EF 50mm f/1.8`、`Canon EF 85mm f/1.8 USM`、`Canon EF 100mm f/2.8 Macro`）、**1 组基于真实 Canon EOS 6D Mark II + EF 50mm f/1.2L 14-bit `.CR2` RAW 焦堆栈拟合的 5 阶经验标定预设**，以及 **4 支风格化物理模拟预设**（`Petzval 风格旋焦`、`Trioplan 风格泡泡`、带焦平面补偿的 `Cooke 风格 2× 变形宽银幕`、`RF 35mm 风格微距`）；支持连续调节**光圈（`f/1.2–f/16`）**、**焦距（`24–200 mm`，含对焦呼吸效应）**及**多边形光圈叶片（圆形 / 5 / 6 / 7 / 9 叶片）**。
- **限定范围的分档加速与独立峰值显存（`Eco / Balanced / Cinema`）**：在 RTX 4090（`garden` `.ply`）上相对 `PolyLens-v2`（16 层，64 spp）实测：`Eco`（10 层，16 spp）提速 **`5.8×–13.0×`**（PyTorch 峰值显存 `237–734 MiB`）；`Balanced`（12 层，24 spp）提速 **`4.6×–8.9×`**（`313–874 MiB`）；采样预算对齐的 `Cinema`（16 层，64 spp）在 `garden` 上提速 **`2.25×–2.73×`**（`855–1887 MiB`），在线性 HDR `flower` 上提速 **`1.26×–1.63×`**；支持**零重光栅化渐进累积**（`16 → 128 spp`，单子帧实测 `0.62–1.39 ms`）。
- **摄影暗房 Web 工作台（`openlens-studio`）**：默认仅绑定 `127.0.0.1` 的安全本地暗房，具备多会话独立场景与渐进累积隔离、二进制 WebSocket 推流（540p/720p `Eco`/`Balanced` 服务端渲染+JPEG 编码实测 `3.41–5.01 ms`，原始 JSON 见 [assets/studio_latency.json](assets/studio_latency.json)）、点击对焦深度探测（`384px` 深度图 + 5×5 中值近似）、三选二实时分屏卷帘对比（`Pinhole` / `2.5D 深度模糊` / `OpenLensGS 真 3D`）、完全离线可运行的 `--demo` 内置场景模式，以及 `15–60 FPS` 可配 H.264 MP4 关键帧样片导出。

---

## 视觉效果对比

### 1. 前景遮挡大光圈失焦压力测试：64-spp/96px 2.5D 深度模糊 vs. OpenLensGS 真 3D

<div align="center">
<img src="assets/hero2_3d_vs_25d_battle.gif" width="90%" alt="64-spp 96px 2.5D 深度模糊与 OpenLensGS 真 3D 分屏对比"/>
<br/>
<img src="assets/hero2_3d_vs_25d_battle.png" width="94%" alt="64-spp 96px 2.5D 深度模糊与 OpenLensGS 真 3D 及 4.0 倍前景边缘线性放大"/>
</div>

> **测试协议与选区披露**：基于约 500 万高斯点的真实 Mip-NeRF 360 `garden` `.ply`（`960×540`，`Canon EF 50mm f/1.8`，**两者完全相同的对焦深度**对焦于远景绿植；注：该 500 万点场景独立于下文 10 万–100 万点性能基准表）。两种方法均采用 **64 采样/像素**：2.5D 基线使用 64 采样 Vogel 采样盘、最大 `96 px` 模糊半径与前景感知加权；**OpenLensGS** 采用 `Cinema (64 spp)` 深度分层孔径积分。下方 **`4.0×` 线性裁剪放大框**（从 `960×540` 中裁剪 `240×135 px`）自动定位在 `|3D − 2.5D|` 差异最大的前景边缘区域，用于展示部分遮挡下的光学差异。即使将 2.5D 提升至 64 采样与 96 px 大半径，单层后处理仍在前景枯叶与桌缘附近留下明显的暗边伪影与硬轮廓；而 OpenLensGS 的真 3D 深度分层积分呈现出更顺滑的半透明前景虚化过渡。

### 2. 连续拉焦、焦距变焦与标准 SH3 `.PLY` 互操作演示

<div align="center">
<img src="assets/hero3_focus_rack_and_zoom.gif" width="90%" alt="真实 DSLR HDR 拉焦与 3DGS-DR 标准 SH3 PLY 演示"/>
</div>

> **样片说明**：仓库内置的完整展示视频 [assets/openlens_gs_showcase.mp4](assets/openlens_gs_showcase.mp4) 规格为 `1280×720`、**`30 FPS`**（`900 帧`，`30.0 秒`，H.264 编码）；Darkroom Studio 与 `scripts/export_reel.py` 均支持自定义导出 `15–60 FPS` MP4 视频。

---

## 环境依赖与快速开始

### 运行前提
- **Python**：`>= 3.10`
- **GPU 与 CUDA 编译链**：支持 CUDA 的 NVIDIA 显卡、版本匹配的 **CUDA Toolkit (`nvcc`)**、**`ninja`** 与 C++17/20 编译器（首次运行需 JIT 编译 `FastPolyLens-v3` CUDA 扩展）。
- **核心 Python 依赖**：CUDA 版 `torch>=2.6.0` 与 **`gsplat>=1.5.3`**（通过运行时签名动态检测兼容 `gsplat 1.5.x` 8 元组 `fully_fused_projection` / `isect_tiles` 与 `gsplat_3dgut` 9 元组接口）。

### 三步快速上手（`--demo` 支持 100% 离线运行）

```bash
# 1. 克隆仓库并安装暗房工作台依赖
git clone https://github.com/yongxuqixiang/OpenLensGS.git && cd OpenLensGS
pip install -e ".[studio]"

# 2. 零外部数据即刻启动暗房工作台（加载内置程序化 3DGS 散景场景）：
openlens-studio --demo --port 7860

# 或直接加载本地标准 3DGS .ply 文件（默认安全绑定 127.0.0.1）：
openlens-studio --ply /path/to/point_cloud.ply --port 7860
```

> **安全默认策略（`openlens-studio`）**：
> - 默认仅监听 **`127.0.0.1`**（本机回环地址），并对 WebSocket 握手及全部写操作 HTTP `POST` 接口（`/api/scene`、`/api/preview_spline`、`/api/export`）执行严格的 `scheme://host:port` `Origin` 校验。
> - 默认**禁止**前端加载任意服务器路径；仅当显式传入 `--allow-dir /path/to/scenes`（可重复）时允许访问白名单目录（并在自动发现与加载时二次解析并拦截越界符号链接）；若需绑定非本机地址，建议启用 `--token <SECRET>`（或环境变量 `OPENLENS_STUDIO_TOKEN`）。
> - 每个 WebSocket 会话持有**独立的场景与渐进累积器状态**，后台 MP4 导出采用单队列有界并发并绑定不可变场景快照，防止多会话切换或导出时串帧。
> - `.pt` 权重默认使用 **`torch.load(..., weights_only=True)`** 安全加载；仅对完全可信的本地历史 checkpoint 显式传入 `--trust-checkpoint`。

### 命令行离线渲染与可配帧率 MP4 导出

```bash
# 使用 Petzval 风格 85mm f/1.8 渲染单帧静图
openlens-render --ply scene.ply --lens petzval_85_swirly --f-number 1.8 --tier cinema --out petzval.png

# 导出 H.264 拉焦/变焦/分屏/镜头轮播 MP4 样片（支持 15–60 FPS；--demo 可完全离线运行）
python scripts/export_reel.py --ply scene.ply --preset focus_rack --lens cooke_anamorphic_2x --fps 60 --res 1280x720 --out reel.mp4
python scripts/export_reel.py --demo --preset lens_carousel --fps 30 --res 960x540 --out demo_reel.mp4
```

---

## 场景格式兼容矩阵

| 格式 / 来源 | 支持程度 | 行为说明与限制 |
|---|---|---|
| **标准 3DGS `.ply`**（Inria 3DGS、`gsplat`、Nerfstudio、PostShot、SuperSplat、`3DGS-DR`） | **完整支持** | 解析 `x,y,z`、`f_dc_0..2`、`f_rest_*`（SH0–SH3）、`scale_0..2`（对数尺度）、`rot_0..3`（四元数）与 logit `opacity`（若为预激活 `[0,1]` 透明度，请在 `load_ply_scene` 传入 `linear_opacity=True`）。 |
| **高阶球谐 `.ply`（SH4+）** | **部分支持（截断）** | 自动截断至 SH3（15 项 rest 通道）并触发 `RuntimeWarning`。 |
| **2DGS 面元 `.ply`（`scale_0..1`）** | **近似支持** | 以薄圆盘近似（`scale_2 = 0.05 * min(s0, s1)`），不等价于原生 2DGS 光线-面元求交。 |
| **彩色点云 `.ply`（`red, green, blue`）** | **基础支持** | 按 SH0 球谐加载并自动估算点云尺度与透明度。 |
| **纯延迟着色 `.ply`**（如缺少烘焙 `f_dc_*` / RGB 的独立 `Ref-GS` 导出） | **仅几何** | 可正常加载几何，但缺失的 SH/RGB 颜色默认填零（黑色），不执行独立反照率/反射延迟着色。 |
| **PyTorch `.pt` 权重**（线性 HDR / `gsplat`） | **完整支持（安全默认）** | 默认 `weights_only=True` 加载；仅本地可信历史权重可显式开启 `trust_checkpoint=True` / `--trust-checkpoint`。 |

---

## 速度、峰值显存与消费级显卡性能评测

> **评测口径与透明披露**：
> - **实测宿主显卡**：`NVIDIA GeForce RTX 4090`（**44.4 GiB / 48 GB 版本**），PyTorch `2.13.0+cu130`，CUDA `13.0`。
> - **对称外层端到端计时**：`OpenLensGS` 与 `PolyLens-v2` 均使用外层 CUDA Events 包裹完整 `render()` 调用（渐进模式包含完整累积 `lerp_` 与色调映射），原始数据见 `benchmarks/results/lowend_gpu_benchmark.json`。
> - **独立峰值显存（MiB）**：按各档位独立重置统计 `torch.cuda.max_memory_allocated()`，不包含约 300–500 MiB 的基础 CUDA 驱动/上下文开销。
> - **PSNR / SSIM 口径**：以 `PolyLens-v2 (16 层, 64 spp)` 渲染结果为参考计算**渲染器间一致性指标**（HDR 经 ACES 色调映射），并非真实物理相机的真值误差。
> - **消费级显卡列（`RTX 3060`、`RTX 4060`、`RTX 3050 Laptop 6GB`）**：均为**未经实机校准的解析屋顶线估算值**（基于 RTX 4090 分阶段实测耗时与官方带宽/算力参数缩放，其中 `RTX 3050 Laptop 6GB` 已按 96-bit GDDR6 修正为 **`144 GB/s`**），**并非消费级实卡实测结果**；移动端实际帧率会受 TGP 功耗墙与驱动开销影响。

<div align="center">
<img src="benchmarks/results/fig_openlens_speed_vram_roofline.png" width="94%" alt="OpenLensGS 外层端到端速度、独立峰值显存与未校准屋顶线估算"/>
</div>

### 1. 分辨率与高斯规模测试矩阵（`garden` `.ply`，`Canon EF 50mm f/1.8`，跨规模固定相机与焦平面）

| 配置 | 档位 / 方法 | RTX 4090 耗时 ↓ | RTX 4090 FPS ↑ | 相对 v2 加速 | 峰值显存 (MiB) ↓ | 相对 v2 PSNR ↑ | SSIM ↑ | RTX 3060 *(估算)* | RTX 4060 *(估算)* | RTX 3050 6GB *(估算)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **720p / 100k GS** | PolyLens-v2 (16 层, 64 spp) | 14.24 ms | 70.2 | 1.00× | 740 | ∞ | 1.0000 | 18 FPS | 16 FPS | 8 FPS |
| **720p / 100k GS** | **OpenLens Eco** (10 层, 16 spp) | **1.47 ms** | **680.8** | **9.70×** | **237** | 38.34 dB | 0.9914 | 210 FPS | 174 FPS | 91 FPS |
| **720p / 100k GS** | **OpenLens Balanced** (12 层, 24 spp) | **1.99 ms** | **503.0** | **7.16×** | **313** | **41.88 dB** | **0.9947** | 152 FPS | 128 FPS | 66 FPS |
| **720p / 100k GS** | OpenLens Eco+Prog (总计 128 spp) | 7.94 ms | 125.9 | 1.79× | 258 | 43.25 dB | 0.9961 | 43 FPS | 40 FPS | 20 FPS |
| **720p / 100k GS** | OpenLens Cinema (16 层, 64 spp) | 5.57 ms | 179.6 | 2.56× | 855 | **48.81 dB** | **0.9990** | 52 FPS | 45 FPS | 23 FPS |
| **720p / 500k GS** | PolyLens-v2 (16 层, 64 spp) | 14.52 ms | 68.9 | 1.00× | 855 | ∞ | 1.0000 | 17 FPS | 16 FPS | 8 FPS |
| **720p / 500k GS** | **OpenLens Eco** (10 层, 16 spp) | **1.92 ms** | **521.1** | **7.57×** | **361** | 36.51 dB | 0.9854 | 167 FPS | 136 FPS | 71 FPS |
| **720p / 500k GS** | **OpenLens Balanced** (12 层, 24 spp) | **2.48 ms** | **402.6** | **5.85×** | **444** | **39.82 dB** | **0.9915** | 126 FPS | 104 FPS | 54 FPS |
| **720p / 500k GS** | OpenLens Cinema (16 层, 64 spp) | 6.07 ms | 164.8 | 2.39× | 1000 | **47.47 dB** | **0.9987** | 48 FPS | 41 FPS | 21 FPS |
| **1080p / 1M GS** | PolyLens-v2 (16 层, 64 spp) | 34.58 ms | 28.9 | 1.00× | 1593 | ∞ | 1.0000 | 7 FPS | 7 FPS | 3 FPS |
| **1080p / 1M GS** | **OpenLens Eco** (10 层, 16 spp) | **3.56 ms** | **281.1** | **9.72×** | **734** | 36.69 dB | 0.9863 | 88 FPS | 73 FPS | 38 FPS |
| **1080p / 1M GS** | **OpenLens Balanced** (12 层, 24 spp) | **4.72 ms** | **211.8** | **7.33×** | **874** | **39.83 dB** | **0.9896** | 64 FPS | 54 FPS | 28 FPS |
| **1080p / 1M GS** | OpenLens Eco+Prog (总计 128 spp) | 15.01 ms | 66.6 | 2.30× | 782 | **41.93 dB** | **0.9939** | 19 FPS | 18 FPS | 9 FPS |
| **1080p / 1M GS** | OpenLens Cinema (16 层, 64 spp) | 14.27 ms | 70.1 | 2.42× | 1887 | **46.27 dB** | **0.9980** | 19 FPS | 17 FPS | 9 FPS |

*完整 6 组 `garden` 配置（`720p/1080p × 100k/500k/1M`）详见 [benchmarks/results/LOWEND_GPU_BENCHMARK.md](benchmarks/results/LOWEND_GPU_BENCHMARK.md)：`Eco` 提速 `5.78×–12.99×`（`237–734 MiB`），`Balanced` 提速 `4.60×–8.94×`（`313–874 MiB`），`Eco+Prog (128 spp)` 提速 `1.72×–2.33×`（`258–782 MiB`），`Cinema` 提速 `2.25×–2.73×`（`855–1887 MiB`）。由于预计算 Half4 Mipmap 与 LUT 缓存，`Cinema` 档位峰值显存高于 `PolyLens-v2`。*

### 2. 线性 HDR 保真度与暗房服务端推流延迟

- **线性 HDR 渲染器一致性**（`flower`，`720p`，`317k GS`，相对 `PolyLens-v2 S=64`，ACES 色调映射）：
  - `canon_ef50_f18`：`Cinema 9.13 ms`（`109.6 FPS`，`1.63×`，`1200 MiB`，`52.18 dB`）· `Balanced 3.60 ms`（`278.1 FPS`，`4.13×`，`655 MiB`，`44.10 dB`）· `Eco 2.81 ms`（`356.3 FPS`，`5.28×`，`578 MiB`，`40.18 dB`）· `Eco+Prog 128 spp 11.02 ms`（`90.7 FPS`，`1.35×`，`620 MiB 峰值`，`44.65 dB`）。
  - `petzval_85_swirly`：`Cinema 13.77 ms`（`72.6 FPS`，`1.26×`，`1203 MiB`，`46.35 dB`）· `Balanced 3.68 ms`（`272.0 FPS`，`4.72×`，`658 MiB`，`41.81 dB`）· `Eco 2.79 ms`（`358.6 FPS`，`6.22×`，`580 MiB`，`38.80 dB`）· `Eco+Prog 128 spp 11.56 ms`（`86.5 FPS`，`1.50×`，`623 MiB 峰值`，`44.38 dB`）。
- **暗房工作台服务端渲染 + JPEG 编码延迟**（RTX 4090 48GB，`Sponza`，`335k GS`，`Petzval 风格 85mm f/1.8`；原始 JSON 见 [assets/studio_latency.json](assets/studio_latency.json)，可由 `scripts/bench_studio_latency.py` 复测；*仅统计服务端渲染与编码，不含网络传输及浏览器解码显示*）：
  - `960×540`：`Eco 3.41 ms`（`1.87 ms` CUDA + `1.22 ms` JPEG = `293.3 SRV FPS`，`146 MiB` 活跃显存）· `Balanced 3.90 ms`（`256.4 SRV FPS`，`167 MiB`）· `Cinema 5.69 ms`（`175.7 SRV FPS`，`277 MiB`）。
  - `1280×720`：`Eco 4.30 ms`（`2.02 ms` CUDA + `1.99 ms` JPEG = `232.6 SRV FPS`，`177 MiB` 活跃显存）· `Balanced 5.01 ms`（`199.6 SRV FPS`，`206 MiB`）· `Cinema 7.98 ms`（`125.3 SRV FPS`，`387 MiB`）。

---

## 内置 8 个光学预设（透明来源分类）

| 预设 ID | 名称 | 来源分类 | 光学特征与建模依据 | 标称焦距 / 光圈 |
|---|---|---|---|---|
| `canon_ef50_f18` | Canon EF 50mm f/1.8 | **光学处方拟合** | 经典双高斯中性焦外与轻微口径蚀（`ef50mm_f1.8.json` 专利处方） | 50 mm · f/1.8 |
| `canon_ef85_f18` | Canon EF 85mm f/1.8 USM | **光学处方拟合** | 人像焦外分离与自然边角猫眼（`ef85mm_f1.8.json` 专利处方） | 85 mm · f/1.8 |
| `canon_ef100_f28_macro` | Canon EF 100mm f/2.8 Macro | **光学处方拟合** | 长焦平场压缩与高微反差（`ef100mm_f2.8.json` 专利处方） | 100 mm · f/2.8 |
| `canon_50mm_f14_raw_cal` | Canon EF 50mm f/1.2L @ f/2.5 *(RAW 标定)* | **实拍 RAW 5 阶经验标定** | 直接以 `f/2.5` 为原生参考光圈（`stop_scale = 1.0`，完整保留 100% 标定得到的 1/3/5 阶瞳孔系数与三光阑渐晕，支持连续收缩光圈 `f/2.5–f/16`）在 Canon EOS 6D Mark II + EF 50mm f/1.2L 14-bit `.CR2` 焦堆栈上拟合（`fitted_presets.json` 内置留出测试指标：`PSNR 28.79 dB`、角部点阵 `NCC 0.9798`、位移 `MAE 0.85 px`、相对照度 `RI RMSE 0.0445`；保留原预设 ID 以兼容 API） | 50 mm · f/2.5 |
| `petzval_85_swirly` | Petzval 风格 85mm f/1.8 | **风格化物理模拟** | 合成 1840 风格四片式匹兹伐双合透镜斯涅尔光线追迹处方，呈现强场曲与切向旋焦 | 85 mm · f/1.8 |
| `trioplan_100_bubble` | Trioplan 风格 100mm f/2.8 | **风格化物理模拟** | 基于 EF 100mm f/2.8 叠加风格化三阶过校正球差亮边焦散（泡泡焦外） | 100 mm · f/2.8 |
| `cooke_anamorphic_2x` | Cooke 风格 2× 变形 50mm | **风格化物理模拟** | 基于 EF 50mm 叠加焦平面补偿的 2:1 水平瞳孔压缩（保持合焦主体清晰）与柔和水平蓝光炫光 | 50 mm · f/2.0 *(可扩至 f/1.6)* |
| `canon_rf35_f18_macro` | Canon RF 35mm 风格 f/1.8 | **风格化物理模拟** | 基于全画幅 Canon EF 35mm f/2.0 处方（`ef35mm_f2.0.json`）瞳孔缩放至 `f/1.8` 并含轴向色差 | 35 mm · f/1.8 |

---

## 核心加速架构（`FastPolyLens-v3`）

1. **持久化 GPU 工作区与融合 2048-bin CUDA 深度直方图**：用单遍 CUDA 直方图内核替代全数组 `torch.quantile` 排序，并在帧间复用已分配的 GPU 工作区缓存。
2. **预计算平滑径向-孔径光线查表（`Nr=64` LUT）**：仅在镜头、焦距、光圈或对焦距离变化时求值 5 阶多项式光线传输；逐像素积分循环仅执行 L1 缓存线性 FMA 层求交与解析光圈/口径蚀裁剪。
3. **Tile 级活跃分层 `uint32_t` 位掩码（`__ffs`）与锐利区域 `S=1` 直通**：每个 `16×16` Tile 仅遍历非空膨胀深度层，透射率 `< 1e-3` 即提前退出，合焦 Tile 退化为单光线采样。
4. **焦点带自适应多分辨率分层**：合焦带维持 `1.0×` 原生分辨率，大失焦前/背景层降为 `0.5×` 分辨率光栅化，显著降低 `Eco` 与 `Balanced` 档位的光栅填充率、Mipmap 开销与显存占用。
5. **零重光栅化渐进时间累积**：交互拖拽运行在 `Eco (16 spp)` 或 `Balanced (24 spp)`；视角静止后直接复用缓存深度层叠加旋转子帧（RTX 4090 `720p–1080p` 实测单子帧 `0.62–1.39 ms`）平滑精修至 `128 spp`。

---

## 自动化测试

```bash
# 运行离线单元测试（CUDA 引擎、场景加载器、Studio 安全校验、二进制 WS 与 60 FPS MP4 导出）
python tests/run_all.py
```

---

## 技术定位与致谢

**OpenLensGS** 定位为面向 3DGS 社区开发者、摄影爱好者与视效创作者的开源实时物理镜头模拟引擎与交互式暗房工作台。

谨向以下开源工作与数据集致谢：
- [**3D Gaussian Splatting**](https://github.com/graphdeco-inria/gaussian-splatting)（Kerbl et al., SIGGRAPH 2023）与 [**gsplat**](https://github.com/nerfstudio-project/gsplat)（Ye et al.）
- [**Learning Lens Blur Fields**](https://github.com/estherlin/learning-lens-blur-fields)（Lin et al., IEEE TPAMI 2025, MIT），发布了真实手机与全画幅单反（Canon EOS 6D Mark II + EF 50mm f/1.2L 14-bit `.CR2` RAW）焦堆栈数据集，为 `canon_50mm_f14_raw_cal` 经验标定提供了实拍依据
- [**lenssimulator.photo**](https://lenssimulator.photo/)，启发了本项目的虚拟镜头包暗房交互体验
- [**3DGS-DR**](https://github.com/gapszju/3DGS-DR)（SIGGRAPH 2024）与 **Mip-NeRF 360** 提供的测试场景

## 开源协议

本项目基于 [MIT 协议](LICENSE)开源。
