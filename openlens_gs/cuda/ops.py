"""Standalone zero-sync CUDA preprocessing ops for OpenLensGS:
  1. Direct-indexed packed Spherical Harmonics evaluation (deg 0..3) with fused LDR/HDR clamp
  2. Zero-CPU-sync 256-bin shared-memory CoC histogram quantile kernel (replaces torch.quantile!)
  3. Fused CoC stratification + per-slab mean inv_z_mm & mean CoC reduction (replaces scatter_add_!)
  4. Zero-CPU-sync focus-band assignment & half-res defocused Gaussian preparation
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.cpp_extension import load_inline

_OPS_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// =========================================================================
// Kernel 0: Zero-Copy Direct-Indexed SH Evaluation (degree 0..3) + Clamp
// =========================================================================
__global__ void eval_sh_packed_kernel(
    const float* __restrict__ means,
    const float* __restrict__ shs,
    const int64_t* __restrict__ g_ids,
    float cam_off_x, float cam_off_y, float cam_off_z,
    float clamp_max,
    float* __restrict__ out_rgb,
    int nnz, int K, int degree
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nnz) return;

    int64_t gid = g_ids[idx];
    const float* m = means + gid * 3;
    const float* cptr = shs + gid * (int64_t)K * 3;

    float dx = m[0] + cam_off_x;
    float dy = m[1] + cam_off_y;
    float dz = m[2] + cam_off_z;

    float r = 0.2820947917738781f * cptr[0];
    float g = 0.2820947917738781f * cptr[1];
    float b = 0.2820947917738781f * cptr[2];

    if (degree >= 1 && K >= 4) {
        float inorm = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
        float x = dx * inorm;
        float y = dy * inorm;
        float z = dz * inorm;

        float c1y = -0.48860251190292f * y;
        float c1z =  0.48860251190292f * z;
        float c1x = -0.48860251190292f * x;

        r += c1y * cptr[3]  + c1z * cptr[6]  + c1x * cptr[9];
        g += c1y * cptr[4]  + c1z * cptr[7]  + c1x * cptr[10];
        b += c1y * cptr[5]  + c1z * cptr[8]  + c1x * cptr[11];

        if (degree >= 2 && K >= 9) {
            float z2 = z * z;
            float fTmp0B = -1.092548430592079f * z;
            float fC1 = x * x - y * y;
            float fS1 = 2.0f * x * y;
            float p4 = 0.5462742152960395f * fS1;
            float p5 = fTmp0B * y;
            float p6 = 0.9461746957575601f * z2 - 0.3153915652525201f;
            float p7 = fTmp0B * x;
            float p8 = 0.5462742152960395f * fC1;

            r += p4*cptr[12] + p5*cptr[15] + p6*cptr[18] + p7*cptr[21] + p8*cptr[24];
            g += p4*cptr[13] + p5*cptr[16] + p6*cptr[19] + p7*cptr[22] + p8*cptr[25];
            b += p4*cptr[14] + p5*cptr[17] + p6*cptr[20] + p7*cptr[23] + p8*cptr[26];

            if (degree >= 3 && K >= 16) {
                float fTmp0C = -2.285228997322329f * z2 + 0.4570457994644658f;
                float fTmp1B =  1.445305721320277f * z;
                float fC2 = x * fC1 - y * fS1;
                float fS2 = x * fS1 + y * fC1;
                float p9  = -0.5900435899266435f * fS2;
                float p10 =  fTmp1B * fS1;
                float p11 =  fTmp0C * y;
                float p12 =  z * (1.865881662950577f * z2 - 1.119528997770346f);
                float p13 =  fTmp0C * x;
                float p14 =  fTmp1B * fC1;
                float p15 = -0.5900435899266435f * fC2;

                r += p9*cptr[27] + p10*cptr[30] + p11*cptr[33] + p12*cptr[36] + p13*cptr[39] + p14*cptr[42] + p15*cptr[45];
                g += p9*cptr[28] + p10*cptr[31] + p11*cptr[34] + p12*cptr[37] + p13*cptr[40] + p14*cptr[43] + p15*cptr[46];
                b += p9*cptr[29] + p10*cptr[32] + p11*cptr[35] + p12*cptr[38] + p13*cptr[41] + p14*cptr[44] + p15*cptr[47];
            }
        }
    }

    out_rgb[idx * 3 + 0] = fminf(fmaxf(r + 0.5f, 0.0f), clamp_max);
    out_rgb[idx * 3 + 1] = fminf(fmaxf(g + 0.5f, 0.0f), clamp_max);
    out_rgb[idx * 3 + 2] = fminf(fmaxf(b + 0.5f, 0.0f), clamp_max);
}

// =========================================================================
// Kernel 1: Zero-Sync 2048-Bin CoC Histogram Quantile (replaces torch.quantile!)
// 0.125px resolution, 8KB shared memory, single 256-thread block -> <15us!
// =========================================================================
__global__ void coc_hist_quantile_kernel(
    const float* __restrict__ depths,
    float* __restrict__ q_bounds_out, // [2]
    int nnz, float coc_scale, float inv_zf, float coc_clip
) {
    __shared__ int s_hist[2048];
    int tid = threadIdx.x;
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();

    int stride = max(1, nnz / 16384);
    int n_samp = (nnz + stride - 1) / stride;
    float inv_span = 2047.0f / (2.0f * coc_clip);

    for (int k = tid; k < n_samp; k += 256) {
        int i = k * stride;
        if (i < nnz) {
            float z = fmaxf(depths[i], 0.05f);
            float c = coc_scale * (inv_zf - 1.0f / z);
            c = fminf(fmaxf(c, -coc_clip), coc_clip);
            int bin = max(0, min(2047, (int)rintf((c + coc_clip) * inv_span)));
            atomicAdd(&s_hist[bin], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int total = max(n_samp, 1);
        int t_lo = max(0, (int)(0.002f * (float)total));
        int t_hi = max(t_lo, (int)(0.998f * (float)total));
        int acc = 0;
        int b_lo = 0, b_hi = 2047;
        bool found_lo = false;
        for (int b = 0; b < 2048; ++b) {
            acc += s_hist[b];
            if (!found_lo && acc >= t_lo) { b_lo = b; found_lo = true; }
            if (acc >= t_hi) { b_hi = b; break; }
        }
        float bin_w = (2.0f * coc_clip) / 2047.0f;
        float c_lo = -coc_clip + (float)b_lo * bin_w;
        float c_hi = -coc_clip + (float)b_hi * bin_w;
        if (c_hi < c_lo + 1e-3f) c_hi = c_lo + 1e-3f;
        q_bounds_out[0] = c_lo;
        q_bounds_out[1] = c_hi;
    }
}

// =========================================================================
// Kernel 2: Fused Stratify + Slab Mean (inv_z_mm, coc) Reduction
// =========================================================================
__global__ void stratify_and_invz_kernel(
    const float* __restrict__ depths,
    const int32_t* __restrict__ radii,
    const float* __restrict__ opacities,
    const float* __restrict__ q_bounds,
    int64_t* __restrict__ slab_ids_out,
    float* __restrict__ w_sum_out,       // [L] zero-initialized
    float* __restrict__ w_invz_out,      // [L] zero-initialized
    float* __restrict__ w_coc_out,       // [L] zero-initialized
    int nnz, int L,
    float coc_scale, float inv_zf, float scene_to_mm,
    float coc_clip, float arsinh_sigma
) {
    __shared__ float s_w[32];
    __shared__ float s_wiz[32];
    __shared__ float s_wc[32];
    if (threadIdx.x < L) {
        s_w[threadIdx.x] = 0.0f;
        s_wiz[threadIdx.x] = 0.0f;
        s_wc[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float c_lo = q_bounds[0];
    float c_hi = fmaxf(q_bounds[1], c_lo + 1e-4f);
    float inv_sig = 1.0f / fmaxf(arsinh_sigma, 1e-4f);
    float p_lo = asinhf(c_lo * inv_sig);
    float p_hi = fmaxf(asinhf(c_hi * inv_sig), p_lo + 1e-5f);
    float dpsi = (p_hi - p_lo) / (float)max(L, 1);
    float p_start = p_lo;
    if (c_lo < 0.0f && c_hi > 0.0f && L > 1) {
        float lf = floorf(-p_lo / fmaxf(dpsi, 1e-6f) + 0.5f);
        lf = fminf(fmaxf(lf, 0.0f), (float)(L - 1));
        p_start = -(lf + 0.5f) * dpsi;
    }
    float inv_dpsi = 1.0f / fmaxf(dpsi, 1e-6f);
    float inv_s2mm = 1.0f / fmaxf(scene_to_mm, 1e-4f);

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nnz) {
        float z = fmaxf(depths[idx], 0.05f);
        float inv_z = 1.0f / z;
        float c = coc_scale * (inv_zf - inv_z);
        c = fminf(fmaxf(c, -coc_clip), coc_clip);

        int sid = 0;
        if (L > 1) {
            float p = asinhf(c * inv_sig);
            sid = (int)floorf((p - p_start) * inv_dpsi);
            sid = max(0, min(L - 1, sid));
        }
        slab_ids_out[idx] = (int64_t)sid;

        float area = (float)radii[idx * 2 + 0] * (float)radii[idx * 2 + 1];
        area = fminf(fmaxf(area, 1.0f), 256.0f);
        float w = opacities[idx] * area;

        atomicAdd(&s_w[sid], w);
        atomicAdd(&s_wiz[sid], w * (inv_z * inv_s2mm));
        atomicAdd(&s_wc[sid], w * c);
    }
    __syncthreads();

    if (threadIdx.x < L && s_w[threadIdx.x] > 0.0f) {
        atomicAdd(&w_sum_out[threadIdx.x], s_w[threadIdx.x]);
        atomicAdd(&w_invz_out[threadIdx.x], s_wiz[threadIdx.x]);
        atomicAdd(&w_coc_out[threadIdx.x], s_wc[threadIdx.x]);
    }
}

// =========================================================================
// Kernel 3: Finalize Slab Stats + Zero-Sync Focus-Band Partitioning (L -> L_hi + L_lo)
// Picks the L_hi slabs with smallest |mean_coc| as full-res focal slabs (band=0)
// and remaining L_lo = L - L_hi heavily defocused slabs as half-res (band=1)!
// =========================================================================
__global__ void finalize_slabs_and_bands_kernel(
    const float* __restrict__ w_sum,
    const float* __restrict__ w_invz,
    const float* __restrict__ w_coc,
    float* __restrict__ slab_inv_z_mm,   // [L]
    float* __restrict__ slab_abs_coc,    // [L]
    int32_t* __restrict__ slab_band,     // [L] 0=hi (full-res), 1=lo (half-res)
    int32_t* __restrict__ slab_local,    // [L] index inside band [0..L_hi-1] or [0..L_lo-1]
    int L, int L_hi, float default_inv_z_mm
) {
    if (threadIdx.x != 0) return;

    float abs_c[32];
    for (int l = 0; l < L; ++l) {
        float ws = w_sum[l];
        if (ws > 1e-6f) {
            slab_inv_z_mm[l] = w_invz[l] / ws;
            abs_c[l] = fabsf(w_coc[l] / ws);
        } else {
            slab_inv_z_mm[l] = default_inv_z_mm;
            abs_c[l] = 1e6f; // empty slabs can go to low-res band cleanly
        }
        slab_abs_coc[l] = (ws > 1e-6f) ? abs_c[l] : 0.0f;
        slab_band[l] = 1;
    }

    if (L_hi >= L) {
        for (int l = 0; l < L; ++l) {
            slab_band[l] = 0;
            slab_local[l] = l;
        }
        return;
    }

    // Select exactly L_hi slabs with smallest |mean_coc|
    bool chosen[32];
    for (int l = 0; l < L; ++l) chosen[l] = false;
    for (int k = 0; k < L_hi; ++k) {
        int best = -1;
        float best_val = 1e30f;
        for (int l = 0; l < L; ++l) {
            if (!chosen[l] && abs_c[l] < best_val) {
                best_val = abs_c[l];
                best = l;
            }
        }
        if (best >= 0) {
            chosen[best] = true;
            slab_band[best] = 0;
        }
    }

    int hi_cnt = 0, lo_cnt = 0;
    for (int l = 0; l < L; ++l) {
        if (slab_band[l] == 0) {
            slab_local[l] = hi_cnt++;
        } else {
            slab_local[l] = lo_cnt++;
        }
    }
}

// =========================================================================
// Kernel 4: Fused Zero-Sync Band Split for Multi-Resolution gsplat Rasterization
// Sets radii=(0,0) on inactive Gaussians so gsplat emits ZERO tiles with ZERO sync!
// For half-res band: means2d_lo = 0.5 * means2d, conics_lo = 4.0 * conics, radii_lo = (r+1)>>1.
// =========================================================================
__global__ void split_gaussians_bands_kernel(
    const int64_t* __restrict__ slab_ids,
    const int32_t* __restrict__ slab_band,
    const int32_t* __restrict__ slab_local,
    const float* __restrict__ means2d,    // [nnz, 2]
    const int32_t* __restrict__ radii,    // [nnz, 2]
    const float* __restrict__ conics,     // [nnz, 3]
    int64_t* __restrict__ hi_slab_ids,
    int32_t* __restrict__ hi_radii,
    int64_t* __restrict__ lo_slab_ids,
    int32_t* __restrict__ lo_radii,
    float* __restrict__ lo_means2d,
    float* __restrict__ lo_conics,
    int nnz
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nnz) return;

    int sid = (int)slab_ids[i];
    int band = slab_band[sid];
    int loc = slab_local[sid];

    int rx = radii[i * 2 + 0];
    int ry = radii[i * 2 + 1];

    if (band == 0) {
        hi_slab_ids[i] = (int64_t)loc;
        hi_radii[i * 2 + 0] = rx;
        hi_radii[i * 2 + 1] = ry;

        lo_slab_ids[i] = 0;
        lo_radii[i * 2 + 0] = 0;
        lo_radii[i * 2 + 1] = 0;
        lo_means2d[i * 2 + 0] = 0.0f;
        lo_means2d[i * 2 + 1] = 0.0f;
        lo_conics[i * 3 + 0] = 1.0f;
        lo_conics[i * 3 + 1] = 0.0f;
        lo_conics[i * 3 + 2] = 1.0f;
    } else {
        hi_slab_ids[i] = 0;
        hi_radii[i * 2 + 0] = 0;
        hi_radii[i * 2 + 1] = 0;

        lo_slab_ids[i] = (int64_t)loc;
        lo_radii[i * 2 + 0] = (rx > 0) ? max(1, (rx + 1) >> 1) : 0;
        lo_radii[i * 2 + 1] = (ry > 0) ? max(1, (ry + 1) >> 1) : 0;
        lo_means2d[i * 2 + 0] = 0.5f * means2d[i * 2 + 0];
        lo_means2d[i * 2 + 1] = 0.5f * means2d[i * 2 + 1];
        lo_conics[i * 3 + 0] = 4.0f * conics[i * 3 + 0];
        lo_conics[i * 3 + 1] = 4.0f * conics[i * 3 + 1];
        lo_conics[i * 3 + 2] = 4.0f * conics[i * 3 + 2];
    }
}

torch::Tensor eval_sh_packed_cuda(
    torch::Tensor means,
    torch::Tensor shs,
    torch::Tensor g_ids,
    float cam_off_x, float cam_off_y, float cam_off_z,
    float clamp_max,
    int degree
) {
    int nnz = (int)g_ids.size(0);
    int K = (int)shs.size(1);
    auto out = torch::empty({nnz, 3}, means.options());
    if (nnz == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    int threads = 256;
    int blocks = (nnz + threads - 1) / threads;
    eval_sh_packed_kernel<<<blocks, threads, 0, stream>>>(
        means.data_ptr<float>(),
        shs.data_ptr<float>(),
        g_ids.data_ptr<int64_t>(),
        cam_off_x, cam_off_y, cam_off_z,
        clamp_max,
        out.data_ptr<float>(),
        nnz, K, degree
    );
    return out;
}

void stratify_and_partition_cuda(
    torch::Tensor depths,
    torch::Tensor radii,
    torch::Tensor opacities,
    torch::Tensor q_bounds,      // [2] scratch
    torch::Tensor slab_ids_out,  // [nnz] int64
    torch::Tensor w_sum,         // [L] scratch
    torch::Tensor w_invz,        // [L] scratch
    torch::Tensor w_coc,         // [L] scratch
    torch::Tensor slab_inv_z_mm, // [L] out
    torch::Tensor slab_abs_coc,  // [L] out
    torch::Tensor slab_band,     // [L] int32 out
    torch::Tensor slab_local,    // [L] int32 out
    int L, int L_hi,
    float coc_scale, float inv_zf, float scene_to_mm,
    float coc_clip, float arsinh_sigma, float default_inv_z_mm
) {
    int nnz = (int)depths.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    w_sum.zero_();
    w_invz.zero_();
    w_coc.zero_();

    if (nnz > 0) {
        coc_hist_quantile_kernel<<<1, 256, 0, stream>>>(
            depths.data_ptr<float>(),
            q_bounds.data_ptr<float>(),
            nnz, coc_scale, inv_zf, coc_clip
        );
        int threads = 256;
        int blocks = (nnz + threads - 1) / threads;
        stratify_and_invz_kernel<<<blocks, threads, 0, stream>>>(
            depths.data_ptr<float>(),
            radii.data_ptr<int32_t>(),
            opacities.data_ptr<float>(),
            q_bounds.data_ptr<float>(),
            slab_ids_out.data_ptr<int64_t>(),
            w_sum.data_ptr<float>(),
            w_invz.data_ptr<float>(),
            w_coc.data_ptr<float>(),
            nnz, L, coc_scale, inv_zf, scene_to_mm, coc_clip, arsinh_sigma
        );
    }

    finalize_slabs_and_bands_kernel<<<1, 32, 0, stream>>>(
        w_sum.data_ptr<float>(),
        w_invz.data_ptr<float>(),
        w_coc.data_ptr<float>(),
        slab_inv_z_mm.data_ptr<float>(),
        slab_abs_coc.data_ptr<float>(),
        slab_band.data_ptr<int32_t>(),
        slab_local.data_ptr<int32_t>(),
        L, L_hi, default_inv_z_mm
    );
}

void split_gaussians_bands_cuda(
    torch::Tensor slab_ids,
    torch::Tensor slab_band,
    torch::Tensor slab_local,
    torch::Tensor means2d,
    torch::Tensor radii,
    torch::Tensor conics,
    torch::Tensor hi_slab_ids,
    torch::Tensor hi_radii,
    torch::Tensor lo_slab_ids,
    torch::Tensor lo_radii,
    torch::Tensor lo_means2d,
    torch::Tensor lo_conics
) {
    int nnz = (int)slab_ids.size(0);
    if (nnz == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    int threads = 256;
    int blocks = (nnz + threads - 1) / threads;
    split_gaussians_bands_kernel<<<blocks, threads, 0, stream>>>(
        slab_ids.data_ptr<int64_t>(),
        slab_band.data_ptr<int32_t>(),
        slab_local.data_ptr<int32_t>(),
        means2d.data_ptr<float>(),
        radii.data_ptr<int32_t>(),
        conics.data_ptr<float>(),
        hi_slab_ids.data_ptr<int64_t>(),
        hi_radii.data_ptr<int32_t>(),
        lo_slab_ids.data_ptr<int64_t>(),
        lo_radii.data_ptr<int32_t>(),
        lo_means2d.data_ptr<float>(),
        lo_conics.data_ptr<float>(),
        nnz
    );
}
"""

_OPS_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor eval_sh_packed_cuda(
    torch::Tensor means, torch::Tensor shs, torch::Tensor g_ids,
    float cam_off_x, float cam_off_y, float cam_off_z, float clamp_max, int degree
);
void stratify_and_partition_cuda(
    torch::Tensor depths, torch::Tensor radii, torch::Tensor opacities,
    torch::Tensor q_bounds, torch::Tensor slab_ids_out,
    torch::Tensor w_sum, torch::Tensor w_invz, torch::Tensor w_coc,
    torch::Tensor slab_inv_z_mm, torch::Tensor slab_abs_coc,
    torch::Tensor slab_band, torch::Tensor slab_local,
    int L, int L_hi, float coc_scale, float inv_zf, float scene_to_mm,
    float coc_clip, float arsinh_sigma, float default_inv_z_mm
);
void split_gaussians_bands_cuda(
    torch::Tensor slab_ids, torch::Tensor slab_band, torch::Tensor slab_local,
    torch::Tensor means2d, torch::Tensor radii, torch::Tensor conics,
    torch::Tensor hi_slab_ids, torch::Tensor hi_radii,
    torch::Tensor lo_slab_ids, torch::Tensor lo_radii,
    torch::Tensor lo_means2d, torch::Tensor lo_conics
);
"""

_OPS_EXT = None


def get_ops_ext():
    global _OPS_EXT
    if _OPS_EXT is None:
        build_dir = str(Path(__file__).resolve().parent / "_build" / "openlens_ops_v2")
        os.makedirs(build_dir, exist_ok=True)
        _OPS_EXT = load_inline(
            name="openlens_ops_v2_ext",
            cpp_sources=[_OPS_CPP_SRC],
            cuda_sources=[_OPS_CUDA_SRC],
            functions=[
                "eval_sh_packed_cuda",
                "stratify_and_partition_cuda",
                "split_gaussians_bands_cuda",
            ],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _OPS_EXT
