"""Unit tests for all 8 lens presets, honest provenance categories, and Cooke 2x focus compensation."""
from __future__ import annotations

import time
import unittest

import torch

from openlens_gs.lenses import get_lens, list_lenses, render_lens_psf_preview
from openlens_gs.lenses.polylens_model import eval_basis_and_derivs

EXPECTED_LENS_IDS = [
    "canon_ef50_f18",
    "canon_50mm_f14_raw_cal",
    "canon_ef85_f18",
    "petzval_85_swirly",
    "trioplan_100_bubble",
    "cooke_anamorphic_2x",
    "canon_rf35_f18_macro",
    "canon_ef100_f28_macro",
]

VALID_PROVENANCES = {
    "Prescription-Fitted",
    "Empirical Calibrated 5th-Order Profile",
    "Stylized Physical Simulation",
}


class TestLensPresets(unittest.TestCase):
    def setUp(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def test_all_eight_presets_present_fast_and_honestly_labeled(self):
        metas = list_lenses()
        ids = [m.lens_id for m in metas]
        self.assertEqual(ids, EXPECTED_LENS_IDS)

        for m in metas:
            self.assertIn(m.provenance, VALID_PROVENANCES)
            t0 = time.perf_counter()
            prof = get_lens(m.lens_id, device=self.device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_ms, 500.0, f"Lens {m.lens_id} load too slow: {dt_ms:.1f}ms")

            for fnum in (1.4, 2.8, 8.0):
                for focal in (35.0, 85.0, 135.0):
                    bufs = prof.export_cuda_buffers(focus_mm=1800.0, focal_mm=focal, f_number=fnum)
                    self.assertTrue(torch.isfinite(bufs["c_t_par"]).all())
                    self.assertTrue(torch.isfinite(bufs["c_o_par"]).all())
                    self.assertGreater(float(bufs["stop_scale"]), 0.0)
                    self.assertLessEqual(float(bufs["stop_scale"]), 1.0)

            for rho in (0.05, 0.80):
                psf = render_lens_psf_preview(prof, rho=rho, iris_blades=6, size=64, n_grid=96)
                self.assertEqual(tuple(psf.shape), (64, 64, 3))
                self.assertTrue(torch.isfinite(psf).all())
                self.assertGreater(float(psf.max().item()), 0.1, f"{m.lens_id} PSF blank at rho={rho}")

    def test_cooke_anamorphic_focus_plane_compensation_and_2to1_bokeh(self):
        """Verify Cooke 2x keeps on-focus X span identical to EF50 (no focus-plane leakage!) and ~2:1 defocus oval."""
        ef50 = get_lens("canon_ef50_f18", device="cpu")
        cooke = get_lens("cooke_anamorphic_2x", device="cpu")
        self.assertAlmostEqual(cooke.anamorphic_squeeze, 2.0, places=3)

        def _measure_spans(prof):
            bufs = prof.export_cuda_buffers(focus_mm=2000.0, focal_mm=50.0, f_number=1.6, focus_breathing=False)
            f_ref_px = 960.0 * (50.0 / 36.0)
            inv_zf = 1.0 / 2000.0
            inv_sq = 1.0 / float(bufs["anamorphic_squeeze"])
            u1 = torch.linspace(-1.0, 1.0, 33) * float(bufs["stop_scale"])
            uu, vv = torch.meshgrid(u1, u1, indexing="ij")
            m = (uu ** 2 + vv ** 2) <= float(bufs["stop_scale"]) ** 2
            up, vp = uu[m], vv[m]
            rt = torch.zeros_like(up)
            pe, _, _ = eval_basis_and_derivs(rt, up, vp, prof.even_exps)
            po, _, _ = eval_basis_and_derivs(rt, up, vp, prof.odd_exps)
            tx_raw = pe @ bufs["c_t_par"][1]
            ox_raw = pe @ bufs["c_o_par"][1]
            ty_raw = po @ bufs["c_t_perp"][1]
            oy_raw = po @ bufs["c_o_perp"][1]
            pf_x = tx_raw + inv_zf * ox_raw
            ox_sq = ox_raw * inv_sq
            tx_eff = pf_x - inv_zf * ox_sq

            x_on = f_ref_px * (tx_eff + inv_zf * ox_sq)
            x_bg = f_ref_px * (tx_eff + (1.0 / 4000.0) * ox_sq)
            y_bg = f_ref_px * (ty_raw + (1.0 / 4000.0) * oy_raw)
            return float(x_on.max() - x_on.min()), float((y_bg.max() - y_bg.min()) / (x_bg.max() - x_bg.min()))

        ef_on_x, ef_ratio = _measure_spans(ef50)
        ck_on_x, ck_ratio = _measure_spans(cooke)
        self.assertAlmostEqual(ck_on_x, ef_on_x, delta=0.05, msg="Cooke 2x leaked horizontal blur onto focal plane!")
        self.assertGreater(ck_ratio, 1.85, f"Cooke 2x defocus Y/X ratio too small: {ck_ratio:.2f}")
        self.assertLess(ef_ratio, 1.25)

    def test_raw_calibrated_preset_exact_native_f25_recovery(self):
        """Verify canon_50mm_f14_raw_cal is stored at native f/2.5 with stop_scale=1.0 (100% 1st/3rd/5th pupil recovery)."""
        metas = {m.lens_id: m for m in list_lenses()}
        meta = metas["canon_50mm_f14_raw_cal"]
        self.assertAlmostEqual(meta.f_number_min, 2.5, places=3)

        prof = get_lens("canon_50mm_f14_raw_cal", device="cpu")
        self.assertAlmostEqual(prof.f_number_native, 2.5, places=3)

        buf_25 = prof.export_cuda_buffers(focus_mm=2000.0, focal_mm=50.0, f_number=2.5, focus_breathing=False)
        self.assertAlmostEqual(float(buf_25["stop_scale"]), 1.0, places=6)
        self.assertLess(float((buf_25["c_o_par"] - prof.c_o_par_mm).abs().max().item()), 1e-6)
        self.assertLess(float((buf_25["c_o_perp"] - prof.c_o_perp_mm).abs().max().item()), 1e-6)

        buf_50 = prof.export_cuda_buffers(focus_mm=2000.0, focal_mm=50.0, f_number=5.0, focus_breathing=False)
        self.assertAlmostEqual(float(buf_50["stop_scale"]), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
