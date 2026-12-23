"""Standalone Hamilton-Seidel PolyLens model with analytical focus, zoom, anamorphic squeeze, and polygonal iris."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .compound_optics import CompoundLens


def build_parity_exponents(degree: int = 5) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    """Return (even_exps, odd_exps) ordered by ascending odd total degree (1, 3, 5, ...)."""
    even_exps: List[Tuple[int, int, int]] = []
    odd_exps: List[Tuple[int, int, int]] = []
    for total in range(1, degree + 1, 2):
        for p_rho in range(total + 1):
            for p_upar in range(total - p_rho + 1):
                p_uperp = total - p_rho - p_upar
                if p_uperp % 2 == 0:
                    even_exps.append((p_rho, p_upar, p_uperp))
                else:
                    odd_exps.append((p_rho, p_upar, p_uperp))
    return even_exps, odd_exps


def eval_basis_and_derivs(
    rho: torch.Tensor,
    u_par: torch.Tensor,
    u_perp: torch.Tensor,
    exps: List[Tuple[int, int, int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_d = max(a + b + c for a, b, c in exps)
    r_pows = [torch.ones_like(rho)]
    u_pows = [torch.ones_like(u_par)]
    v_pows = [torch.ones_like(u_perp)]
    for _ in range(max_d):
        r_pows.append(r_pows[-1] * rho)
        u_pows.append(u_pows[-1] * u_par)
        v_pows.append(v_pows[-1] * u_perp)

    zeros = torch.zeros_like(rho)
    phi_list, du_list, dv_list = [], [], []
    for pr, pu, pv in exps:
        rp, up, vp = r_pows[pr], u_pows[pu], v_pows[pv]
        phi_list.append(rp * up * vp)
        du_list.append((pu * rp * u_pows[pu - 1] * vp) if pu > 0 else zeros)
        dv_list.append((pv * rp * up * v_pows[pv - 1]) if pv > 0 else zeros)
    return torch.stack(phi_list, dim=-1), torch.stack(du_list, dim=-1), torch.stack(dv_list, dim=-1)


class PolyLensProfile(nn.Module):
    """Lightweight serialized Hamilton-Seidel compound lens ray-transfer profile.

    Stores raw monomial coefficients directly in focus-centered form:
      x_slab(x_s, u, z, c) = cx_pad + f_ref_px * [ t(x_s, u, c) + (1 / z_mm) * o_mm(x_s, u, c) ]
    with exact dynamic refocusing, continuous f-stop diaphragm, polygonal iris blades,
    focal zoom with focus breathing, and optional anamorphic squeeze (e.g. Cooke 2x).
    """

    def __init__(
        self,
        lens_id: str,
        display_name: str,
        degree: int,
        efl_mm: float,
        f_number_native: float,
        r_max_mm: float,
        focus_mm_ref: float,
        c_pf_par: torch.Tensor,     # [3, Me]
        c_o_par_mm: torch.Tensor,   # [3, Me]
        c_pf_perp: torch.Tensor,    # [3, Mo]
        c_o_perp_mm: torch.Tensor,  # [3, Mo]
        barrel_params: torch.Tensor,  # [3, 5]
        anamorphic_squeeze: float = 1.0,
        anamorphic_flare: float = 0.0,
        breathing_coeff: float = 0.06,
        bubble_ring_boost: float = 0.0,
        cutaway: Optional[List[Dict[str, float | str]]] = None,
        source_note: str = "",
    ):
        super().__init__()
        self.lens_id = lens_id
        self.display_name = display_name
        self.degree = int(degree)
        self.efl_mm = float(efl_mm)
        self.f_number_native = float(f_number_native)
        self.r_max_mm = float(r_max_mm)
        self.focus_mm_ref = float(focus_mm_ref)
        self.anamorphic_squeeze = float(anamorphic_squeeze)
        self.anamorphic_flare = float(anamorphic_flare)
        self.breathing_coeff = float(breathing_coeff)
        self.bubble_ring_boost = float(bubble_ring_boost)
        self.cutaway = cutaway or []
        self.source_note = source_note

        self.even_exps, self.odd_exps = build_parity_exponents(self.degree)
        self.max_deg = int(max(sum(e) for e in self.even_exps + self.odd_exps))
        dev = c_pf_par.device

        self.register_buffer("even_exps_t", torch.tensor(self.even_exps, dtype=torch.int32, device=dev))
        self.register_buffer("odd_exps_t", torch.tensor(self.odd_exps, dtype=torch.int32, device=dev))
        self.register_buffer("c_pf_par", c_pf_par.detach().float().contiguous())
        self.register_buffer("c_o_par_mm", c_o_par_mm.detach().float().contiguous())
        self.register_buffer("c_pf_perp", c_pf_perp.detach().float().contiguous())
        self.register_buffer("c_o_perp_mm", c_o_perp_mm.detach().float().contiguous())
        self.register_buffer("barrel_params", barrel_params.detach().float().contiguous())

    def export_cuda_buffers(
        self,
        focus_mm: Optional[float] = None,
        focal_mm: Optional[float] = None,
        f_number: Optional[float] = None,
        focus_breathing: bool = True,
    ) -> Dict[str, torch.Tensor | float | int]:
        """Export zero-overhead monomial buffers adapted to any dynamic focus, focal zoom, or f-stop!"""
        z_f = float(focus_mm if focus_mm is not None else self.focus_mm_ref)
        z_f = max(z_f, 50.0)
        eff_efl = float(focal_mm if focal_mm is not None else self.efl_mm)
        eff_fnum = float(f_number if f_number is not None else self.f_number_native)

        # Continuous focal zoom scaling & subtle physical focus breathing
        zoom_ratio = self.efl_mm / max(eff_efl, 5.0)
        breath = 1.0 + (self.breathing_coeff * (eff_efl / max(z_f, 150.0)) if focus_breathing else 0.0)
        # Note: f_ref_px = W * eff_efl / sensor_w_mm already scales the FOV when focal_mm changes,
        # so scaling t_par/t_perp by zoom_ratio * breath keeps exact projection scale while preserving aberrations!
        slope_scale = zoom_ratio * breath

        # Aperture scaling relative to native wide-open f-number:
        # When stopping down (eff_fnum >= f_number_native), we shrink pupil sample disk via stop_scale <= 1.0
        # so mechanical barrel clipping relaxes naturally just like a physical iris!
        # When opening wider than native (rare, e.g. f/1.2 on f/1.8 lens), we gently scale o_mm.
        if eff_fnum >= self.f_number_native:
            stop_scale = self.f_number_native / max(eff_fnum, 0.5)
            o_gain = (eff_efl / self.efl_mm)  # entrance pupil radius A = f / (2*N)
        else:
            stop_scale = 1.0
            o_gain = (eff_efl / self.efl_mm) * (self.f_number_native / max(eff_fnum, 0.5))

        c_op = self.c_o_par_mm * (o_gain * zoom_ratio)
        c_ov = self.c_o_perp_mm * (o_gain * zoom_ratio)
        c_pf_p = self.c_pf_par * slope_scale
        c_pf_v = self.c_pf_perp * slope_scale

        # Focus-centered exact refocusing: t = p_f - o_mm / z_f
        inv_zf = 1.0 / z_f
        c_tp = c_pf_p - c_op * inv_zf
        c_tv = c_pf_v - c_ov * inv_zf

        return {
            "even_exps": self.even_exps_t.contiguous(),
            "odd_exps": self.odd_exps_t.contiguous(),
            "c_t_par": c_tp.contiguous(),
            "c_o_par": c_op.contiguous(),
            "c_t_perp": c_tv.contiguous(),
            "c_o_perp": c_ov.contiguous(),
            "barrel_params": self.barrel_params.contiguous(),
            "r_max_mm": float(self.r_max_mm),
            "efl_mm": float(eff_efl),
            "f_number": float(eff_fnum),
            "stop_scale": float(stop_scale),
            "max_deg": int(self.max_deg),
            "anamorphic_squeeze": float(self.anamorphic_squeeze),
            "anamorphic_flare": float(self.anamorphic_flare),
            "bubble_ring_boost": float(self.bubble_ring_boost),
        }

    def to_dict(self) -> Dict:
        return {
            "lens_id": self.lens_id,
            "display_name": self.display_name,
            "degree": self.degree,
            "efl_mm": self.efl_mm,
            "f_number_native": self.f_number_native,
            "r_max_mm": self.r_max_mm,
            "focus_mm_ref": self.focus_mm_ref,
            "c_pf_par": self.c_pf_par.cpu().tolist(),
            "c_o_par_mm": self.c_o_par_mm.cpu().tolist(),
            "c_pf_perp": self.c_pf_perp.cpu().tolist(),
            "c_o_perp_mm": self.c_o_perp_mm.cpu().tolist(),
            "barrel_params": self.barrel_params.cpu().tolist(),
            "anamorphic_squeeze": self.anamorphic_squeeze,
            "anamorphic_flare": self.anamorphic_flare,
            "breathing_coeff": self.breathing_coeff,
            "bubble_ring_boost": self.bubble_ring_boost,
            "cutaway": self.cutaway,
            "source_note": self.source_note,
        }

    @classmethod
    def from_dict(cls, d: Dict, device: str | torch.device = "cuda") -> "PolyLensProfile":
        dev = torch.device(device)
        return cls(
            lens_id=str(d["lens_id"]),
            display_name=str(d["display_name"]),
            degree=int(d["degree"]),
            efl_mm=float(d["efl_mm"]),
            f_number_native=float(d["f_number_native"]),
            r_max_mm=float(d["r_max_mm"]),
            focus_mm_ref=float(d["focus_mm_ref"]),
            c_pf_par=torch.tensor(d["c_pf_par"], dtype=torch.float32, device=dev),
            c_o_par_mm=torch.tensor(d["c_o_par_mm"], dtype=torch.float32, device=dev),
            c_pf_perp=torch.tensor(d["c_pf_perp"], dtype=torch.float32, device=dev),
            c_o_perp_mm=torch.tensor(d["c_o_perp_mm"], dtype=torch.float32, device=dev),
            barrel_params=torch.tensor(d["barrel_params"], dtype=torch.float32, device=dev),
            anamorphic_squeeze=float(d.get("anamorphic_squeeze", 1.0)),
            anamorphic_flare=float(d.get("anamorphic_flare", 0.0)),
            breathing_coeff=float(d.get("breathing_coeff", 0.06)),
            bubble_ring_boost=float(d.get("bubble_ring_boost", 0.0)),
            cutaway=d.get("cutaway", []),
            source_note=str(d.get("source_note", "")),
        )

    @classmethod
    def fit_from_compound_lens(
        cls,
        lens: CompoundLens,
        lens_id: str,
        display_name: str,
        f_number_native: float,
        focus_mm: float = 2000.0,
        degree: int = 5,
        r_max_mm: float = 21.6,
        anamorphic_squeeze: float = 1.0,
        anamorphic_flare: float = 0.0,
        bubble_ring_boost: float = 0.0,
        source_note: str = "",
        device: str | torch.device = "cuda",
    ) -> "PolyLensProfile":
        """Fit an exact focus-centered Hamilton-Seidel polynomial + 3-stop elliptical barrel from Snell ray-tracing."""
        dev = torch.device(device)
        ds = lens.sample_ray_transfer_dataset(
            focus_mm=focus_mm, r_max_mm=r_max_mm, stop_scale=1.0, n_rho=33, n_u=33, device=dev
        )
        even_exps, odd_exps = build_parity_exponents(degree)
        rho = ds["rho"].reshape(-1)
        u_par = ds["u_par"].reshape(-1)
        u_perp = ds["u_perp"].reshape(-1)
        phi_e, _, _ = eval_basis_and_derivs(rho, u_par, u_perp, even_exps)
        phi_o, _, _ = eval_basis_and_derivs(rho, u_par, u_perp, odd_exps)

        c_pf_par = torch.zeros((3, len(even_exps)), dtype=torch.float32, device=dev)
        c_o_par_mm = torch.zeros((3, len(even_exps)), dtype=torch.float32, device=dev)
        c_pf_perp = torch.zeros((3, len(odd_exps)), dtype=torch.float32, device=dev)
        c_o_perp_mm = torch.zeros((3, len(odd_exps)), dtype=torch.float32, device=dev)

        with torch.no_grad():
            for c_idx in range(3):
                mask = ds["v_grid"][c_idx].reshape(-1) > 0.5
                Ae = phi_e[mask].double()
                Ao = phi_o[mask].double()
                t_c = ds["t_grid"][c_idx].reshape(-1, 2)[mask].double()
                o_c = ds["o_grid"][c_idx].reshape(-1, 2)[mask].double()
                pf_c = t_c + o_c / focus_mm

                reg_e = 1e-12 * torch.eye(Ae.shape[1], dtype=torch.float64, device=dev)
                reg_o = 1e-12 * torch.eye(Ao.shape[1], dtype=torch.float64, device=dev)
                c_pf_par[c_idx] = torch.linalg.solve(Ae.T @ Ae + reg_e, Ae.T @ pf_c[:, 0]).float()
                c_o_par_mm[c_idx] = torch.linalg.solve(Ae.T @ Ae + reg_e, Ae.T @ o_c[:, 0]).float()
                c_pf_perp[c_idx] = torch.linalg.solve(Ao.T @ Ao + reg_o, Ao.T @ pf_c[:, 1]).float()
                c_o_perp_mm[c_idx] = torch.linalg.solve(Ao.T @ Ao + reg_o, Ao.T @ o_c[:, 1]).float()

        # Fit 3-stop elliptical mechanical barrel mask
        v_gt = ds["v_grid"][1].reshape(-1)
        on_axis = rho < 1e-4
        r_disk_on = torch.hypot(u_par[on_axis], u_perp[on_axis])
        r0_init = float(r_disk_on[v_gt[on_axis] > 0.5].max().item()) if (v_gt[on_axis] > 0.5).any() else 0.92
        barrel = nn.Parameter(
            torch.tensor(
                [
                    [r0_init, 0.0, 0.0, 0.0, 0.0],
                    [r0_init * 1.15, 0.0, 0.45, 0.0, 0.0],
                    [r0_init * 1.15, 0.0, -0.45, 0.0, 0.0],
                ],
                dtype=torch.float32,
                device=dev,
            )
        )
        opt = torch.optim.Adam([barrel], lr=0.04)
        r2 = rho * rho
        r3 = r2 * rho
        for step in range(300):
            sharp = 12.0 + 38.0 * (step / 300.0)
            mask_p = torch.ones_like(rho)
            for k in range(3):
                rk0 = barrel[k, 0].abs().clamp_min(0.05)
                ek = (1.0 + barrel[k, 4] * r2).clamp(0.3, 3.0)
                rk = (rk0 + barrel[k, 1] * r2).clamp_min(0.05)
                ck = 0.0 if k == 0 else (barrel[k, 2] * rho + barrel[k, 3] * r3)
                margin = rk * rk - (ek * (u_par - ck) ** 2 + u_perp ** 2)
                mask_p = mask_p * torch.sigmoid(sharp * margin)
            loss = F.binary_cross_entropy(mask_p.clamp(1e-5, 1.0 - 1e-5), v_gt)
            opt.zero_grad()
            loss.backward()
            opt.step()

        return cls(
            lens_id=lens_id,
            display_name=display_name,
            degree=degree,
            efl_mm=float(ds["efl_mm"].item()),
            f_number_native=f_number_native,
            r_max_mm=r_max_mm,
            focus_mm_ref=focus_mm,
            c_pf_par=c_pf_par,
            c_o_par_mm=c_o_par_mm,
            c_pf_perp=c_pf_perp,
            c_o_perp_mm=c_o_perp_mm,
            barrel_params=barrel.detach(),
            anamorphic_squeeze=anamorphic_squeeze,
            anamorphic_flare=anamorphic_flare,
            bubble_ring_boost=bubble_ring_boost,
            cutaway=lens.cutaway_geometry(),
            source_note=source_note,
        )
