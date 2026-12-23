"""Standalone sequential Snell multi-element compound lens ray-tracer for OpenLensGS."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

DATA_DIR = Path(__file__).resolve().parent / "data"
# Fraunhofer spectral lines in micrometers: C (Red 656.3nm), d (Green 587.6nm), F (Blue 486.1nm)
LAMBDA_RGB: Tuple[float, float, float] = (0.6563, 0.5876, 0.4861)


def parse_material(mat_str: str) -> Tuple[float, float]:
    if not mat_str or mat_str.lower() == "air":
        return 1.0, 1e9
    parts = mat_str.split("/")
    nd = float(parts[0])
    vd = float(parts[1]) if len(parts) > 1 else 1e9
    return nd, vd


def ior_at_wavelength(nd: float, vd: float, wl_um: float) -> float:
    if nd <= 1.0001 or vd > 1e6:
        return 1.0
    inv_F2 = 1.0 / (0.4861 ** 2)
    inv_C2 = 1.0 / (0.6563 ** 2)
    inv_d2 = 1.0 / (0.5876 ** 2)
    B = ((nd - 1.0) / vd) / (inv_F2 - inv_C2)
    A = nd - B * inv_d2
    return A + B / (wl_um ** 2)


@dataclass
class OpticalSurface:
    stype: str       # "Spheric", "Aspheric", "Stop"
    z_vertex: float  # mm along +z (front=0 -> sensor=d_sensor)
    r_clear: float   # clear aperture radius (mm)
    c: float         # curvature 1/roc (1/mm)
    k: float         # conic constant
    ai: List[float]  # even aspheric terms [a4, a6, ...]
    n1_d: float
    v1_d: float
    n2_d: float
    v2_d: float


class CompoundLens:
    """Exact sequential Snell's-law 3D compound lens ray-tracer (float64)."""

    def __init__(self, name: str, surfaces: List[OpticalSurface], d_sensor: float, r_sensor: float = 21.6):
        self.name = name
        self.surfaces = surfaces
        self.d_sensor_init = float(d_sensor)
        self.r_sensor = float(r_sensor)
        self.stop_idx = next(i for i, s in enumerate(surfaces) if s.stype == "Stop")
        self.efl, self.d_sensor_inf = self._calibrate_paraxial()
        self.d_sensor = self.d_sensor_inf

    @classmethod
    def from_json(cls, path: Path | str, name: Optional[str] = None) -> "CompoundLens":
        path = Path(path)
        data = json.loads(path.read_text())
        surfs: List[OpticalSurface] = []
        z = 0.0
        prev_n, prev_v = 1.0, 1e9
        for s in data["surfaces"]:
            st = s["type"]
            if st in ("Aperture", "Stop"):
                st = "Stop"
                n2, v2 = prev_n, prev_v
                c, k, ai = 0.0, 0.0, []
            else:
                mat2 = s.get("mat2", "air")
                n2, v2 = parse_material(mat2)
                if "c" in s:
                    c = float(s["c"])
                elif "(c)" in s:
                    c = float(s["(c)"])
                elif "roc" in s and abs(float(s["roc"])) > 1e-9:
                    c = 1.0 / float(s["roc"])
                else:
                    c = 0.0
                k = float(s.get("k", 0.0))
                ai = [float(x) for x in s.get("ai", [])]
            z_cur = float(s["d"]) if "d" in s else z
            surfs.append(
                OpticalSurface(
                    stype=st,
                    z_vertex=z_cur,
                    r_clear=float(s["r"]),
                    c=c,
                    k=k,
                    ai=ai,
                    n1_d=prev_n,
                    v1_d=prev_v,
                    n2_d=n2,
                    v2_d=v2,
                )
            )
            z = z_cur + float(s.get("d_next", 0.0))
            prev_n, prev_v = n2, v2
        d_sensor = float(data.get("d_sensor", z))
        r_sensor = float(data.get("r_sensor", 21.6))
        return cls(name or data.get("info", path.stem), surfs, d_sensor, r_sensor)

    @classmethod
    def make_vintage_petzval_85mm(cls) -> "CompoundLens":
        """1840 Joseph Petzval 85mm f/1.8 (dramatic tangential swirly bokeh & strong mechanical cat's-eye)."""
        scale = 0.85
        raw = [
            ("Spheric",   98.45 * scale, 11.0 * scale, 26.0 * scale, "1.5168/64.2"),
            ("Spheric",  -83.29 * scale,  3.5 * scale, 26.0 * scale, "1.6540/33.8"),
            ("Spheric", -1200.0 * scale, 36.0 * scale, 25.0 * scale, "air"),
            ("Stop",       0.0,          34.0 * scale, 22.0 * scale, "air"),
            ("Spheric",   59.01 * scale, 10.5 * scale, 22.0 * scale, "1.6204/60.3"),
            ("Spheric",  -54.36 * scale,  2.8 * scale, 22.0 * scale, "1.7440/27.8"),
            ("Spheric", -549.37 * scale, 55.0 * scale, 21.0 * scale, "air"),
        ]
        return cls._from_raw_table("Vintage Petzval 85mm f/1.8", raw)

    @classmethod
    def make_trioplan_100mm(cls) -> "CompoundLens":
        """Vintage Meyer-Optik Trioplan 100mm f/2.8 Cooke Triplet (pronounced soap-bubble bokeh rings)."""
        # Classic 3-element air-spaced Cooke triplet (100mm f/2.8) with over-corrected spherical rim caustic
        raw = [
            ("Spheric",   44.2,  6.2, 19.2, "1.6127/58.6"),
            ("Spheric", -320.0, 12.4, 18.8, "air"),
            ("Spheric",  -48.5,  2.4, 15.2, "1.6200/36.4"),
            ("Spheric",   42.8,  4.8, 15.0, "air"),
            ("Stop",       0.0,  9.5, 14.5, "air"),
            ("Spheric",  165.0,  5.6, 17.5, "1.6127/58.6"),
            ("Spheric",  -46.4, 78.0, 17.8, "air"),
        ]
        return cls._from_raw_table("Vintage Trioplan 100mm f/2.8", raw)

    @classmethod
    def _from_raw_table(cls, name: str, raw: List[Tuple[str, float, float, float, str]]) -> "CompoundLens":
        surfs: List[OpticalSurface] = []
        z = 0.0
        prev_n, prev_v = 1.0, 1e9
        for st, roc, d_next, r_clear, mat2 in raw:
            n2, v2 = parse_material(mat2) if st != "Stop" else (prev_n, prev_v)
            c = (1.0 / roc) if (st != "Stop" and abs(roc) > 1e-6) else 0.0
            surfs.append(OpticalSurface(st, z, r_clear, c, 0.0, [], prev_n, prev_v, n2, v2))
            z += d_next
            prev_n, prev_v = n2, v2
        return cls(name, surfs, d_sensor=z, r_sensor=21.6)

    def cutaway_geometry(self) -> List[Dict[str, float | str]]:
        """Export lightweight surface profile for Studio SVG lens cutaway rendering."""
        return [
            {
                "type": s.stype,
                "z": round(float(s.z_vertex), 2),
                "r": round(float(s.r_clear), 2),
                "c": round(float(s.c), 5),
                "n2": round(float(s.n2_d), 3),
            }
            for s in self.surfaces
        ]

    def _sag_and_grad(self, s: OpticalSurface, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r2 = x * x + y * y
        if s.stype == "Stop" or (abs(s.c) < 1e-12 and not s.ai):
            return torch.full_like(r2, s.z_vertex), torch.zeros_like(x), torch.zeros_like(y)
        c, k = s.c, s.k
        disc = (1.0 - (1.0 + k) * (c * c) * r2).clamp_min(1e-6)
        sq = torch.sqrt(disc)
        z = s.z_vertex + (c * r2) / (1.0 + sq)
        dz_dr2 = 0.5 * c / sq
        if s.ai:
            r2_pow = r2
            for idx_a, a in enumerate(s.ai):
                power_r2 = idx_a + 2
                r2_pow = r2_pow * r2
                z = z + a * r2_pow
                dz_dr2 = dz_dr2 + (power_r2 * a) * (r2_pow / r2.clamp_min(1e-12))
        return z, 2.0 * x * dz_dr2, 2.0 * y * dz_dr2

    def _intersect_surface(self, s: OpticalSurface, o: torch.Tensor, d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if s.stype == "Stop" or (abs(s.c) < 1e-12 and not s.ai):
            t = (s.z_vertex - o[:, 2]) / d[:, 2]
            p = o + t.unsqueeze(-1) * d
            valid = (p[:, 0] ** 2 + p[:, 1] ** 2) <= (s.r_clear ** 2)
            nrm = torch.zeros_like(p)
            nrm[:, 2] = 1.0
            return p, nrm, valid

        t = (s.z_vertex - o[:, 2]) / d[:, 2]
        for _ in range(8):
            p = o + t.unsqueeze(-1) * d
            z_s, gx, gy = self._sag_and_grad(s, p[:, 0], p[:, 1])
            f = p[:, 2] - z_s
            df_dt = d[:, 2] - gx * d[:, 0] - gy * d[:, 1]
            denom = torch.where(df_dt.abs() < 1e-8, torch.sign(df_dt + 1e-12) * 1e-8, df_dt)
            t = t - f / denom

        p = o + t.unsqueeze(-1) * d
        z_s, gx, gy = self._sag_and_grad(s, p[:, 0], p[:, 1])
        r2 = p[:, 0] ** 2 + p[:, 1] ** 2
        valid = (r2 <= (s.r_clear ** 2)) & ((p[:, 2] - z_s).abs() < 1e-2)
        if abs(s.c) > 1e-12:
            valid = valid & ((1.0 - (1.0 + s.k) * (s.c ** 2) * r2) > 1e-5)
        nrm = F.normalize(torch.stack([-gx, -gy, torch.ones_like(gx)], dim=-1), dim=-1)
        return p, nrm, valid

    def _refract(self, d: torch.Tensor, nrm: torch.Tensor, n_from: float, n_to: float) -> Tuple[torch.Tensor, torch.Tensor]:
        cos_i = -(d * nrm).sum(dim=-1, keepdim=True)
        nrm = torch.where(cos_i < 0, -nrm, nrm)
        cos_i = cos_i.abs()
        eta = n_from / n_to
        sin2_t = (eta * eta) * (1.0 - cos_i * cos_i)
        valid = sin2_t.squeeze(-1) < (1.0 - 1e-6)
        cos_t = torch.sqrt((1.0 - sin2_t).clamp_min(1e-8))
        d_out = F.normalize(eta * d + (eta * cos_i - cos_t) * nrm, dim=-1)
        return d_out, valid

    @torch.no_grad()
    def trace_backward(
        self,
        o_sensor: torch.Tensor,
        d_init: torch.Tensor,
        wl_um: float = 0.5876,
        stop_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = torch.ones(o_sensor.shape[0], dtype=torch.bool, device=o_sensor.device)
        cur_o, cur_d = o_sensor.clone(), F.normalize(d_init, dim=-1)
        for idx in range(len(self.surfaces) - 1, -1, -1):
            s = self.surfaces[idx]
            orig_r = s.r_clear
            if idx == self.stop_idx:
                s.r_clear = orig_r * stop_scale
            p, nrm, v_hit = self._intersect_surface(s, cur_o, cur_d)
            s.r_clear = orig_r
            valid = valid & v_hit
            if s.stype != "Stop":
                n_from = ior_at_wavelength(s.n2_d, s.v2_d, wl_um)
                n_to = ior_at_wavelength(s.n1_d, s.v1_d, wl_um)
                cur_d, v_ref = self._refract(cur_d, nrm, n_from, n_to)
                valid = valid & v_ref
            cur_o = p
        t0 = (0.0 - cur_o[:, 2]) / cur_d[:, 2]
        o_ref = cur_o + t0.unsqueeze(-1) * cur_d
        valid = valid & (cur_d[:, 2] < -1e-4)
        return o_ref, cur_d, valid

    @torch.no_grad()
    def _calibrate_paraxial(self) -> Tuple[float, float]:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        h = 0.5
        cur_o = torch.tensor([[h, 0.0, -100.0]], dtype=torch.float64, device=dev)
        cur_d = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64, device=dev)
        for s in self.surfaces:
            p, nrm, _ = self._intersect_surface(s, cur_o, cur_d)
            if s.stype != "Stop":
                n1 = ior_at_wavelength(s.n1_d, s.v1_d, 0.5876)
                n2 = ior_at_wavelength(s.n2_d, s.v2_d, 0.5876)
                cur_d, _ = self._refract(cur_d, nrm, n1, n2)
            cur_o = p
        z_focus_inf = float((cur_o[0, 2] - cur_o[0, 0] * cur_d[0, 2] / cur_d[0, 0]).item())
        efl = float((-h * cur_d[0, 2] / cur_d[0, 0]).item())
        return abs(efl), z_focus_inf

    @torch.no_grad()
    def focus_at_distance_mm(self, z_obj_mm: float, wl_um: float = 0.5876, stop_scale: float = 1.0) -> float:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        r_front = self.surfaces[0].r_clear * 0.65 * min(stop_scale, 1.0)
        ys = torch.linspace(0.5, max(r_front, 1.0), 32, dtype=torch.float64, device=dev)
        o = torch.zeros((32, 3), dtype=torch.float64, device=dev)
        o[:, 2] = -z_obj_mm
        target = torch.zeros((32, 3), dtype=torch.float64, device=dev)
        target[:, 1] = ys
        cur_o, cur_d = o, F.normalize(target - o, dim=-1)
        valid = torch.ones(32, dtype=torch.bool, device=dev)
        for idx, s in enumerate(self.surfaces):
            orig_r = s.r_clear
            if idx == self.stop_idx:
                s.r_clear = orig_r * stop_scale
            p, nrm, vh = self._intersect_surface(s, cur_o, cur_d)
            s.r_clear = orig_r
            valid = valid & vh
            if s.stype != "Stop":
                n1 = ior_at_wavelength(s.n1_d, s.v1_d, wl_um)
                n2 = ior_at_wavelength(s.n2_d, s.v2_d, wl_um)
                cur_d, vr = self._refract(cur_d, nrm, n1, n2)
                valid = valid & vr
            cur_o = p
        vo, vd = cur_o[valid], cur_d[valid]
        slope = vd[:, 1] / vd[:, 2]
        z_opt = float(((vo[:, 2] * slope - vo[:, 1]) * slope).sum().item() / (slope * slope).sum().clamp_min(1e-12).item())
        self.d_sensor = z_opt
        return z_opt

    @torch.no_grad()
    def estimate_exit_pupil(self, device: torch.device, stop_scale: float = 1.0) -> Tuple[float, float]:
        angles = torch.linspace(0.01, 0.78, 256, dtype=torch.float64, device=device)
        o_s = torch.zeros((256, 3), dtype=torch.float64, device=device)
        o_s[:, 2] = self.d_sensor
        d_s = torch.stack([torch.sin(angles), torch.zeros_like(angles), -torch.cos(angles)], dim=-1)
        cur_o, cur_d = o_s, d_s
        valid = torch.ones(256, dtype=torch.bool, device=device)
        for idx in range(len(self.surfaces) - 1, self.stop_idx - 1, -1):
            s = self.surfaces[idx]
            orig_r = s.r_clear
            if idx == self.stop_idx:
                s.r_clear = orig_r * stop_scale
            p, nrm, vh = self._intersect_surface(s, cur_o, cur_d)
            s.r_clear = orig_r
            valid = valid & vh
            if s.stype != "Stop":
                n_from = ior_at_wavelength(s.n2_d, s.v2_d, 0.5876)
                n_to = ior_at_wavelength(s.n1_d, s.v1_d, 0.5876)
                cur_d, vr = self._refract(cur_d, nrm, n_from, n_to)
                valid = valid & vr
            cur_o = p
        max_angle = float(angles[valid].max().item()) if valid.any() else 0.3
        z_aim = self.surfaces[-1].z_vertex
        r_aim = abs(self.d_sensor - z_aim) * math.tan(min(max_angle * 1.08, 1.15))
        r_aim = min(r_aim, self.surfaces[-1].r_clear * 1.05)
        return z_aim, r_aim

    @torch.no_grad()
    def sample_ray_transfer_dataset(
        self,
        focus_mm: float,
        r_max_mm: float = 21.6,
        stop_scale: float = 1.0,
        n_rho: int = 33,
        n_u: int = 33,
        device: torch.device = torch.device("cuda"),
    ) -> Dict[str, torch.Tensor]:
        self.focus_at_distance_mm(focus_mm, wl_um=LAMBDA_RGB[1], stop_scale=stop_scale)
        z_aim, r_aim = self.estimate_exit_pupil(device, stop_scale=stop_scale)

        rhos = torch.linspace(0.0, r_max_mm, n_rho, dtype=torch.float64, device=device)
        us = torch.linspace(-1.0, 1.0, n_u, dtype=torch.float64, device=device)
        rr, uu, vv = torch.meshgrid(rhos, us, us, indexing="ij")

        n_tot = rr.numel()
        o_s = torch.zeros((n_tot, 3), dtype=torch.float64, device=device)
        o_s[:, 0] = rr.reshape(-1)
        o_s[:, 2] = self.d_sensor
        t_a = torch.stack(
            [uu.reshape(-1) * r_aim, vv.reshape(-1) * r_aim, torch.full((n_tot,), z_aim, dtype=torch.float64, device=device)],
            dim=-1,
        )
        d_s = F.normalize(t_a - o_s, dim=-1)

        o_grid = torch.zeros((3, n_rho, n_u, n_u, 2), dtype=torch.float32, device=device)
        t_grid = torch.zeros((3, n_rho, n_u, n_u, 2), dtype=torch.float32, device=device)
        v_grid = torch.zeros((3, n_rho, n_u, n_u), dtype=torch.float32, device=device)

        for c_idx, wl in enumerate(LAMBDA_RGB):
            o_ref, d_out, val = self.trace_backward(o_s, d_s, wl_um=wl, stop_scale=stop_scale)
            dz_pos = (-d_out[:, 2]).clamp_min(1e-6)
            tx = -d_out[:, 0] / dz_pos
            ty = -d_out[:, 1] / dz_pos
            ox = -o_ref[:, 0]
            oy = -o_ref[:, 1]
            o_grid[c_idx] = torch.stack([ox, oy], dim=-1).reshape(n_rho, n_u, n_u, 2).float()
            t_grid[c_idx] = torch.stack([tx, ty], dim=-1).reshape(n_rho, n_u, n_u, 2).float()
            v_grid[c_idx] = val.reshape(n_rho, n_u, n_u).float()

        return {
            "rho": (rr / r_max_mm).float(),
            "u_par": uu.float(),
            "u_perp": vv.float(),
            "o_grid": o_grid,
            "t_grid": t_grid,
            "v_grid": v_grid,
            "r_max_mm": torch.tensor(r_max_mm, device=device),
            "efl_mm": torch.tensor(self.efl, device=device),
            "focus_mm": torch.tensor(focus_mm, device=device),
            "stop_scale": torch.tensor(stop_scale, device=device),
            "d_sensor_mm": torch.tensor(self.d_sensor, device=device),
        }
