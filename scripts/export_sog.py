"""Export full-resolution, full-SH3 3DGS scenes to PlayCanvas SOG v2 (`.sog`) archives.

Matches PlayCanvas Engine 2.25.0 `SogData` / `gsplatSogVS` / `gsplatSogSHVS` (version 2)
byte-for-byte:
  - Spatial 3D Morton ordering for high lossless WebP compression ratios
  - `means_l.webp`, `means_u.webp` (16-bit log-space coordinates)
  - `quats.webp` (smallest-three unit quaternion packing, `alpha = 252 + qmode`)
  - `scales.webp` + 256-entry `scales.codebook` (1D k-means on log-scales)
  - `sh0.webp` + 256-entry `sh0.codebook` (1D k-means on `f_dc`, linear opacity in alpha)
  - `shN_centroids.webp` (960 x H, 64 clusters/row x 15 coeffs) + `shN_labels.webp` +
    256-entry `shN.codebook` (GPU mini-batch k-means on 45-D SH1-SH3 vectors)
  - Single standard `ZIP_STORED` `.sog` bundle readable directly by PlayCanvas `SogBundleParser`

Zero machine-local absolute paths are written into `manifest.json` or `meta.json`.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData


def morton_order_indices(xyz: np.ndarray) -> np.ndarray:
    """Compute 3D Morton (Z-order) permutation using 10-bit quantized coordinates."""
    lo = xyz.min(axis=0)
    hi = xyz.max(axis=0)
    span = np.maximum(hi - lo, 1e-8)
    q = np.clip(np.floor(((xyz - lo) / span) * 1023.0), 0, 1023).astype(np.uint32)

    def part1by2(n: np.ndarray) -> np.ndarray:
        n = (n | (n << 16)) & np.uint32(0x030000FF)
        n = (n | (n << 8)) & np.uint32(0x0300F00F)
        n = (n | (n << 4)) & np.uint32(0x030C30C3)
        n = (n | (n << 2)) & np.uint32(0x09249249)
        return n

    code = part1by2(q[:, 0]) | (part1by2(q[:, 1]) << 1) | (part1by2(q[:, 2]) << 2)
    return np.argsort(code, kind="stable")


def encode_webp_bytes(rgba: np.ndarray) -> bytes:
    """Encode an HxWx4 uint8 RGBA array as lossless WebP bytes."""
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="WEBP", lossless=True, quality=100, method=4)
    return buf.getvalue()


@torch.no_grad()
def kmeans_1d_gpu(values_np: np.ndarray, k: int = 256, iters: int = 25, sample_max: int = 524288) -> Tuple[np.ndarray, np.ndarray]:
    """Fast GPU 1D k-means (sorted quantile init) returning (codebook[k], labels[len])."""
    flat = np.asarray(values_np, dtype=np.float32).reshape(-1)
    n = flat.shape[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if n > sample_max:
        rng = np.random.default_rng(42)
        s_idx = rng.choice(n, size=sample_max, replace=False)
        sample_t = torch.from_numpy(flat[s_idx]).to(device)
    else:
        sample_t = torch.from_numpy(flat).to(device)

    # Sorted quantile initialization spreads centroids cleanly across heavy tails
    qs = torch.linspace(0.0, 1.0, k, device=device)
    centroids = torch.quantile(sample_t, qs).sort().values

    # Lloyd iterations on sorted 1D centers using searchsorted midpoints
    for _ in range(iters):
        mids = 0.5 * (centroids[:-1] + centroids[1:])
        lbl = torch.bucketize(sample_t, mids)
        sums = torch.zeros(k, device=device, dtype=torch.float64)
        cnts = torch.zeros(k, device=device, dtype=torch.float64)
        sums.scatter_add_(0, lbl, sample_t.double())
        cnts.scatter_add_(0, lbl, torch.ones_like(sample_t, dtype=torch.float64))
        valid = cnts > 0
        if valid.any():
            centroids[valid] = (sums[valid] / cnts[valid]).float()
        centroids = centroids.sort().values

    mids = 0.5 * (centroids[:-1] + centroids[1:])
    labels = np.empty(n, dtype=np.uint8)
    chunk = 2_000_000
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        t_c = torch.from_numpy(flat[s:e]).to(device)
        labels[s:e] = torch.bucketize(t_c, mids).cpu().numpy().astype(np.uint8)

    codebook = centroids.cpu().numpy().astype(np.float32)
    return codebook, labels


@torch.no_grad()
def kmeans_shn_gpu(shn_np: np.ndarray, num_clusters: int = 8192, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Fast GPU batched k-means on (N, 45) SH1-SH3 vectors -> (centroids[K, 45], labels[N])."""
    assert num_clusters % 64 == 0 and num_clusters <= 65536
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(shn_np.reshape(shn_np.shape[0], -1).astype(np.float32)).to(device)
    n, d = x.shape
    k = min(num_clusters, n)
    if k % 64 != 0:
        k = max(64, (k // 64) * 64)

    g = torch.Generator(device=device).manual_seed(42)
    init_idx = torch.randperm(n, generator=g, device=device)[:k]
    c = x[init_idx].clone()
    x_norm2 = (x * x).sum(dim=1, keepdim=True)

    # Batched exact assignment (keeps peak VRAM tiny even at N=1M, K=8192)
    batch = 65536
    labels = torch.empty(n, device=device, dtype=torch.int64)
    for it in range(iters):
        c_norm2 = (c * c).sum(dim=1).unsqueeze(0)  # (1, K)
        c_t = c.t().contiguous()
        sums = torch.zeros_like(c, dtype=torch.float32)
        cnts = torch.zeros(k, device=device, dtype=torch.float32)

        for s in range(0, n, batch):
            e = min(n, s + batch)
            xb = x[s:e]
            # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x c^T
            dist = x_norm2[s:e] + c_norm2 - 2.0 * torch.mm(xb, c_t)
            lbl = dist.argmin(dim=1)
            labels[s:e] = lbl
            sums.index_add_(0, lbl, xb)
            cnts.index_add_(0, lbl, torch.ones(e - s, device=device, dtype=torch.float32))

        non_empty = cnts > 0
        c[non_empty] = sums[non_empty] / cnts[non_empty].unsqueeze(1)
        if not non_empty.all():
            n_empty = int((~non_empty).sum().item())
            re_idx = torch.randint(0, n, (n_empty,), generator=g, device=device)
            c[~non_empty] = x[re_idx]

    return c.cpu().numpy().astype(np.float32), labels.cpu().numpy().astype(np.int32)


def pack_and_verify_sog_v2(
    *,
    xyz: np.ndarray,
    log_scales: np.ndarray,
    quats_wxyz: np.ndarray,
    f_dc: np.ndarray,
    opacity_lin: np.ndarray,
    shn_inria: np.ndarray,
    out_path: Path,
    shn_clusters: int = 8192,
    shn_iters: int = 12,
) -> Dict[str, Any]:
    """Pack full-SH3 Gaussian arrays into a PlayCanvas SOG v2 `.sog` bundle and self-verify."""
    n_raw = xyz.shape[0]
    finite = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(log_scales).all(axis=1)
        & np.isfinite(quats_wxyz).all(axis=1)
        & np.isfinite(f_dc).all(axis=1)
        & np.isfinite(opacity_lin)
        & np.isfinite(shn_inria).all(axis=(1, 2))
    )
    xyz = xyz[finite].astype(np.float32)
    log_scales = np.clip(log_scales[finite], -16.0, 9.0).astype(np.float32)
    quats = quats_wxyz[finite].astype(np.float32)
    f_dc = f_dc[finite].astype(np.float32)
    op = np.clip(opacity_lin[finite], 0.0, 1.0).astype(np.float32)
    shn = shn_inria[finite].astype(np.float32)  # (N, 15, 3)

    # Spatial Morton ordering for dramatically smaller lossless WebP textures
    order = morton_order_indices(xyz)
    xyz = xyz[order]
    log_scales = log_scales[order]
    quats = quats[order]
    f_dc = f_dc[order]
    op = op[order]
    shn = shn[order]

    n = int(xyz.shape[0])
    width = int(math.ceil(math.sqrt(n) / 4.0)) * 4
    height = int(math.ceil(n / width / 4.0)) * 4
    pad_n = width * height

    # 1. Positions: symmetric log mapping -> 16-bit split across means_l (low) & means_u (high)
    means_log = np.sign(xyz) * np.log1p(np.abs(xyz))
    m_min = means_log.min(axis=0).astype(np.float32)
    m_max = means_log.max(axis=0).astype(np.float32)
    m_span = np.maximum(m_max - m_min, 1e-8)
    m_q = np.clip(np.round(((means_log - m_min) / m_span) * 65535.0), 0, 65535).astype(np.uint16)

    means_l_arr = np.full((pad_n, 4), 255, dtype=np.uint8)
    means_u_arr = np.full((pad_n, 4), 255, dtype=np.uint8)
    means_l_arr[:n, :3] = (m_q & 0xFF).astype(np.uint8)
    means_u_arr[:n, :3] = (m_q >> 8).astype(np.uint8)
    means_l_webp = encode_webp_bytes(means_l_arr.reshape(height, width, 4))
    means_u_webp = encode_webp_bytes(means_u_arr.reshape(height, width, 4))

    # 2. Quaternions (w, x, y, z): smallest-three encoding matching PlayCanvas gsplatSogVS v2
    qn = np.linalg.norm(quats, axis=1, keepdims=True)
    bad = qn[:, 0] < 1e-8
    if np.any(bad):
        quats[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        qn[bad] = 1.0
    quats = quats / qn
    qmode = np.argmax(np.abs(quats), axis=1).astype(np.int32)
    row_idx = np.arange(n)
    flip = quats[row_idx, qmode] < 0.0
    quats[flip] = -quats[flip]

    abc = np.empty((n, 3), dtype=np.float32)
    for m in range(4):
        mask = qmode == m
        if not np.any(mask):
            continue
        keep = [j for j in range(4) if j != m]
        abc[mask] = quats[mask][:, keep]

    quats_arr = np.zeros((pad_n, 4), dtype=np.uint8)
    quats_arr[:, 3] = 252
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    quats_arr[:n, :3] = np.clip(np.round((abc * inv_sqrt2 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    quats_arr[:n, 3] = (252 + qmode).astype(np.uint8)
    quats_webp = encode_webp_bytes(quats_arr.reshape(height, width, 4))

    # 3. Scales (log-space) -> 256-entry 1D k-means codebook
    scales_cb, scales_idx = kmeans_1d_gpu(log_scales, k=256, iters=25)
    scales_arr = np.full((pad_n, 4), 255, dtype=np.uint8)
    scales_arr[:n, :3] = scales_idx.reshape(n, 3)
    scales_webp = encode_webp_bytes(scales_arr.reshape(height, width, 4))

    # 4. SH0 (`f_dc`) + linear opacity in alpha -> 256-entry 1D k-means codebook
    sh0_cb, sh0_idx = kmeans_1d_gpu(f_dc, k=256, iters=25)
    sh0_arr = np.zeros((pad_n, 4), dtype=np.uint8)
    sh0_arr[:n, :3] = sh0_idx.reshape(n, 3)
    sh0_arr[:n, 3] = np.clip(np.round(op * 255.0), 0, 255).astype(np.uint8)
    sh0_webp = encode_webp_bytes(sh0_arr.reshape(height, width, 4))

    # 5. SH1-SH3 (`shN`, shape (N, 15, 3)) -> K centroids (960 x K/64) + 256-entry codebook
    centroids_flat, shn_labels = kmeans_shn_gpu(shn, num_clusters=shn_clusters, iters=shn_iters)
    actual_k = int(centroids_flat.shape[0])
    centroids_3d = centroids_flat.reshape(actual_k, 15, 3)
    shn_cb, shn_c_idx = kmeans_1d_gpu(centroids_3d, k=256, iters=25)
    shn_c_idx_3d = shn_c_idx.reshape(actual_k, 15, 3)

    cent_h = actual_k // 64
    cent_w = 64 * 15  # 960 — exact PlayCanvas calcBands(960) == 3
    cent_rgba = np.full((cent_h, cent_w, 4), 255, dtype=np.uint8)
    for cid in range(actual_k):
        u0 = (cid % 64) * 15
        v0 = cid // 64
        cent_rgba[v0, u0:u0 + 15, :3] = shn_c_idx_3d[cid]
    shn_cent_webp = encode_webp_bytes(cent_rgba)

    shn_lbl_arr = np.zeros((pad_n, 4), dtype=np.uint8)
    shn_lbl_arr[:, 3] = 255
    shn_lbl_arr[:n, 0] = (shn_labels & 0xFF).astype(np.uint8)
    shn_lbl_arr[:n, 1] = ((shn_labels >> 8) & 0xFF).astype(np.uint8)
    shn_lbl_webp = encode_webp_bytes(shn_lbl_arr.reshape(height, width, 4))

    # 6. meta.json (PlayCanvas SOG v2 exact schema)
    meta = {
        "version": 2,
        "count": n,
        "means": {
            "mins": [float(x) for x in m_min],
            "maxs": [float(x) for x in m_max],
            "files": ["means_l.webp", "means_u.webp"],
        },
        "scales": {
            "codebook": [float(x) for x in scales_cb],
            "files": ["scales.webp"],
        },
        "quats": {
            "files": ["quats.webp"],
        },
        "sh0": {
            "codebook": [float(x) for x in sh0_cb],
            "files": ["sh0.webp"],
        },
        "shN": {
            "count": actual_k,
            "bands": 3,
            "codebook": [float(x) for x in shn_cb],
            "files": ["shN_centroids.webp", "shN_labels.webp"],
        },
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("meta.json", meta_bytes)
        zf.writestr("means_l.webp", means_l_webp)
        zf.writestr("means_u.webp", means_u_webp)
        zf.writestr("quats.webp", quats_webp)
        zf.writestr("scales.webp", scales_webp)
        zf.writestr("sh0.webp", sh0_webp)
        zf.writestr("shN_centroids.webp", shn_cent_webp)
        zf.writestr("shN_labels.webp", shn_lbl_webp)

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)

    # 7. Exact round-trip decode self-check using PlayCanvas SogData.read formulas
    dec_l = means_l_arr[:n, :3].astype(np.float32)
    dec_u = means_u_arr[:n, :3].astype(np.float32)
    dec_mn = (dec_l + dec_u * 256.0) / 65535.0
    dec_v = m_min + (m_max - m_min) * dec_mn
    dec_xyz = np.sign(dec_v) * (np.exp(np.abs(dec_v)) - 1.0)
    pos_rmse = float(np.sqrt(np.mean((dec_xyz - xyz) ** 2)))

    dec_ls = scales_cb[scales_arr[:n, :3]]
    lscale_rmse = float(np.sqrt(np.mean((dec_ls - log_scales) ** 2)))

    dec_abc = (quats_arr[:n, :3].astype(np.float32) / 255.0 - 0.5) * math.sqrt(2.0)
    dec_d = np.sqrt(np.maximum(0.0, 1.0 - np.sum(dec_abc * dec_abc, axis=1)))
    dec_qm = quats_arr[:n, 3] - 252
    dec_q = np.empty((n, 4), dtype=np.float32)
    for m in range(4):
        mk = dec_qm == m
        if not np.any(mk):
            continue
        if m == 0:
            dec_q[mk] = np.column_stack([dec_d[mk], dec_abc[mk]])
        elif m == 1:
            dec_q[mk] = np.column_stack([dec_abc[mk, 0], dec_d[mk], dec_abc[mk, 1:3]])
        elif m == 2:
            dec_q[mk] = np.column_stack([dec_abc[mk, 0:2], dec_d[mk], dec_abc[mk, 2]])
        else:
            dec_q[mk] = np.column_stack([dec_abc[mk], dec_d[mk]])
    quat_rmse = float(np.sqrt(np.mean((dec_q - quats) ** 2)))

    dec_fdc = sh0_cb[sh0_arr[:n, :3]]
    fdc_rmse = float(np.sqrt(np.mean((dec_fdc - f_dc) ** 2)))

    dec_lbl = shn_lbl_arr[:n, 0].astype(np.int32) + (shn_lbl_arr[:n, 1].astype(np.int32) << 8)
    dec_shn = shn_cb[shn_c_idx_3d[dec_lbl]]
    shn_rmse = float(np.sqrt(np.mean((dec_shn - shn) ** 2)))

    print(
        f"[sog] {out_path.name}: {n:,}/{n_raw:,} splats ({width}x{height}, K={actual_k}) | {size_mb:.2f} MB | "
        f"RMSE pos={pos_rmse:.4f} lsc={lscale_rmse:.4f} quat={quat_rmse:.4f} sh0={fdc_rmse:.4f} shN={shn_rmse:.4f}"
    )
    return {
        "num_splats": n,
        "size_mb": round(size_mb, 2),
        "pos_rmse": round(pos_rmse, 5),
        "shn_rmse": round(shn_rmse, 5),
    }


def load_ply_raw(ply_path: Path) -> Dict[str, np.ndarray]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    xyz = np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], axis=1).astype(np.float32)
    op_raw = np.asarray(v["opacity"], dtype=np.float32)
    op_lin = 1.0 / (1.0 + np.exp(-np.clip(op_raw, -30.0, 30.0)))
    f_dc = np.stack([np.asarray(v["f_dc_0"]), np.asarray(v["f_dc_1"]), np.asarray(v["f_dc_2"])], axis=1).astype(np.float32)
    rest_names = sorted([p.name for p in v.properties if p.name.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
    f_rest_flat = np.stack([np.asarray(v[nm], dtype=np.float32) for nm in rest_names], axis=1)
    # Inria PLY stores f_rest flattened as (N, 3, 15) -> transpose to (N, 15, 3)
    shn = np.ascontiguousarray(f_rest_flat.reshape(-1, 3, 15).transpose(0, 2, 1))
    log_scales = np.stack([np.asarray(v[f"scale_{i}"], dtype=np.float32) for i in range(3)], axis=1)
    quats = np.stack([np.asarray(v[f"rot_{i}"], dtype=np.float32) for i in range(4)], axis=1)
    return {"xyz": xyz, "log_scales": log_scales, "quats": quats, "f_dc": f_dc, "op_lin": op_lin, "shn": shn}


def load_mcmc_ckpt_raw(ckpt_path: Path) -> Dict[str, np.ndarray]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sp = ck["splats"]
    xyz = sp["means"].detach().float().numpy().astype(np.float32)
    log_scales = sp["scales"].detach().float().numpy().astype(np.float32)
    quats = sp["quats"].detach().float().numpy().astype(np.float32)
    op_raw = sp["opacities"].detach().float().numpy().reshape(-1).astype(np.float32)
    op_lin = 1.0 / (1.0 + np.exp(-np.clip(op_raw, -30.0, 30.0)))
    f_dc = sp["sh0"].detach().float().numpy().reshape(-1, 3).astype(np.float32)
    shn = np.ascontiguousarray(sp["shN"].detach().float().numpy().astype(np.float32))  # (N, 15, 3)
    return {"xyz": xyz, "log_scales": log_scales, "quats": quats, "f_dc": f_dc, "op_lin": op_lin, "shn": shn}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pano-iccv-root", type=Path, required=True, help="Root folder containing ray_spherical_gs/ panorama runs")
    ap.add_argument("--mcmc-root", type=Path, required=True, help="Root folder containing 3dgs_mcmc indoor ckpts")
    ap.add_argument("--out-dir", type=Path, default=Path("docs/scenes"))
    ap.add_argument("--shn-clusters", type=int, default=8192)
    ap.add_argument("--shn-iters", type=int, default=12)
    args = ap.parse_args()

    # Load verified camera & focus metadata from existing manifest.json
    mf_path = args.out_dir / "manifest.json"
    prev_by_id: Dict[str, Dict[str, Any]] = {}
    if mf_path.exists():
        for sc in json.loads(mf_path.read_text()).get("scenes", []):
            prev_by_id[sc["id"]] = sc

    specs = [
        (
            "pano_barbershop",
            "360° Indoor · Vintage Barbershop",
            "PlayCanvas SOG v2 · Full SH3",
            "ply",
            args.pano_iccv_root / "ray_spherical_gs" / "vnext_research" / "runs" / "dirB_omnimv_s2d0" / "omniblender" / "barbershop" / "point_cloud" / "iteration_30000" / "point_cloud.ply",
        ),
        (
            "bonsai_indoor",
            "Indoor Studio · LEGO Bonsai",
            "PlayCanvas SOG v2 · Full SH3 · 32.6 dB",
            "ckpt",
            args.mcmc_root / "bonsai" / "ckpts" / "ckpt_29999_rank0.pt",
        ),
        (
            "room_indoor",
            "Indoor Living Room · Grand Piano",
            "PlayCanvas SOG v2 · Full SH3 · 32.1 dB",
            "ckpt",
            args.mcmc_root / "room" / "ckpts" / "ckpt_29999_rank0.pt",
        ),
        (
            "kitchen_indoor",
            "Indoor Kitchen · LEGO Bulldozer",
            "PlayCanvas SOG v2 · Full SH3 · 31.3 dB",
            "ckpt",
            args.mcmc_root / "kitchen" / "ckpts" / "ckpt_29999_rank0.pt",
        ),
        (
            "pano_loft",
            "360° Indoor · Industrial Loft Kitchen",
            "PlayCanvas SOG v2 · Full SH3",
            "ply",
            args.pano_iccv_root / "ray_spherical_gs" / "vnext_research" / "runs" / "dirB_omnimv_s2d0" / "multicam_synthetic" / "loft_inside" / "point_cloud" / "iteration_30000" / "point_cloud.ply",
        ),
    ]

    scenes_out: List[Dict[str, Any]] = []
    for sid, title, subtitle, kind, src_path in specs:
        print(f"[export] Loading {sid} ({kind}) ...")
        raw = load_ply_raw(src_path) if kind == "ply" else load_mcmc_ckpt_raw(src_path)
        out_file = args.out_dir / f"{sid}.sog"
        stats = pack_and_verify_sog_v2(
            xyz=raw["xyz"],
            log_scales=raw["log_scales"],
            quats_wxyz=raw["quats"],
            f_dc=raw["f_dc"],
            opacity_lin=raw["op_lin"],
            shn_inria=raw["shn"],
            out_path=out_file,
            shn_clusters=args.shn_clusters,
            shn_iters=args.shn_iters,
        )
        base = dict(prev_by_id.get(sid, {}))
        entry = {
            "id": sid,
            "title": title,
            "subtitle": f"{subtitle} ({stats['num_splats'] // 1000}k)",
            "file": out_file.name,
            "compressed": "sog_v2",
            "num_splats": stats["num_splats"],
            "source_splats": int(raw["xyz"].shape[0]),
            "size_mb": stats["size_mb"],
            "sh_bands": 3,
            "is_linear_hdr": False,
            "default_lens": base.get("default_lens", "canon_ef50_f18"),
            "default_f_number": base.get("default_f_number", 1.8),
            "focal_mm": base.get("focal_mm", 32.0),
            "eye": base["eye"],
            "target": base["target"],
            "up": base["up"],
            "orbit_radius": base["orbit_radius"],
            "default_focus_depth": base["default_focus_depth"],
            "focus_min": base["focus_min"],
            "focus_max": base["focus_max"],
            "scene_to_mm": base["scene_to_mm"],
            "exposure": base.get("exposure", 1.0),
        }
        scenes_out.append(entry)

    mf = {"version": 4, "format": "sog_v2", "scenes": scenes_out}
    mf_path.write_text(json.dumps(mf, indent=2) + "\n")
    print(f"[export] Wrote {mf_path} ({len(scenes_out)} full-SH3 SOG v2 scenes)")


if __name__ == "__main__":
    main()
