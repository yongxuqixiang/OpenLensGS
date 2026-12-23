"""Self-contained unit tests for 3DGS / 2DGS `.ply` & safe `.pt` loading (ZERO external dataset deps)."""
from __future__ import annotations

import os
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from openlens_gs import create_synthetic_demo_scene, load_scene, write_synthetic_demo_ply


def _write_custom_ply(path: Path, n: int = 128, opacity_val: float = 0.2, sh_degree: int = 4) -> None:
    rng = np.random.default_rng(7)
    k_rest = ((sh_degree + 1) ** 2 - 1) * 3
    fields = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
    ]
    for i in range(k_rest):
        fields.append((f"f_rest_{i}", "f4"))
    fields.extend([
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ])
    arr = np.zeros(n, dtype=fields)
    arr["x"] = rng.normal(0.0, 0.5, size=n)
    arr["y"] = rng.normal(0.0, 0.5, size=n)
    arr["z"] = rng.normal(2.5, 0.3, size=n)
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = 0.5, 0.2, -0.3
    arr["opacity"] = float(opacity_val)
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = -3.0, -3.0, -3.0
    arr["rot_0"] = 1.0
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


class TestSceneLoader(unittest.TestCase):
    def test_synthetic_3dgs_and_2dgs_ply_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_3d = write_synthetic_demo_ply(Path(tmp) / "demo_3dgs.ply", num_gaussians=2048, sh_degree=1, include_scale_z=True)
            p_2d = write_synthetic_demo_ply(Path(tmp) / "demo_2dgs.ply", num_gaussians=2048, sh_degree=0, include_scale_z=False)

            for p in (p_3d, p_2d):
                sc = load_scene(p, device="cpu", width=640, height=360)
                self.assertEqual(sc.num_gaussians, 2048)
                self.assertEqual(sc.scales.shape, (2048, 3))
                self.assertTrue(torch.isfinite(sc.means).all())
                self.assertTrue((sc.scales > 0).all())
                self.assertTrue((sc.opacities >= 0).all() and (sc.opacities <= 1).all())
                self.assertIsNotNone(sc.default_camera)
                self.assertGreater(sc.default_focus_depth, 0.1)

    def test_standard_3dgs_positive_logit_opacity_and_sh4_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sh4_pos_logit.ply"
            _write_custom_ply(p, n=128, opacity_val=0.2, sh_degree=4)
            with warnings.catch_warnings(record=True) as w_rec:
                warnings.simplefilter("always")
                sc = load_scene(p, device="cpu", width=320, height=240)
            # Standard 3DGS PLY MUST decode logit 0.2 -> sigmoid(0.2) = 0.549834 (NOT 0.2!)
            expected_sig = 1.0 / (1.0 + np.exp(-0.2))
            self.assertAlmostEqual(float(sc.opacities.mean().item()), expected_sig, places=4)
            # SH4 must truncate gracefully to SH3 (16 bands) with RuntimeWarning (NOT drop to SH0!)
            self.assertEqual(sc.sh_degree, 3)
            self.assertEqual(sc.shs.shape, (128, 16, 3))
            self.assertTrue(any("SH degree 4" in str(w.message) for w in w_rec))

            # Explicit linear_opacity=True keeps raw 0.2
            sc_lin = load_scene(p, device="cpu", width=320, height=240, linear_opacity=True)
            self.assertAlmostEqual(float(sc_lin.opacities.mean().item()), 0.2, places=4)

    def test_camera_invariant_across_max_gaussians_downsampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_synthetic_demo_ply(Path(tmp) / "demo_full.ply", num_gaussians=4096)
            sc_full = load_scene(p, device="cpu", width=640, height=360)
            sc_sub = load_scene(p, device="cpu", width=640, height=360, max_gaussians=1024)
            self.assertEqual(sc_sub.num_gaussians, 1024)
            self.assertAlmostEqual(sc_full.default_focus_depth, sc_sub.default_focus_depth, places=5)
            self.assertAlmostEqual(sc_full.scene_to_mm, sc_sub.scene_to_mm, places=5)
            np.testing.assert_allclose(sc_full.default_camera.world_to_cam, sc_sub.default_camera.world_to_cam, atol=1e-6)

    def test_safe_pt_weights_only_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            sc0 = create_synthetic_demo_scene(num_gaussians=1024, device="cpu")
            pt_p = Path(tmp) / "safe_scene_hdr.pt"
            torch.save(
                {
                    "means": sc0.means,
                    "quats": sc0.quats,
                    "scales": sc0.scales,
                    "opacities": sc0.opacities,
                    "shs": sc0.shs,
                    "sh_degree": 0,
                    "mode": "hdr",
                },
                pt_p,
            )
            sc1 = load_scene(pt_p, device="cpu", width=640, height=360)  # weights_only=True by default!
            self.assertEqual(sc1.num_gaussians, 1024)
            self.assertTrue(sc1.is_linear_hdr)

    def test_optional_external_ply_if_configured(self):
        ext_ply = os.environ.get("OPENLENS_TEST_REAL_PLY", "").strip()
        if not ext_ply or not Path(ext_ply).exists():
            self.skipTest("Set OPENLENS_TEST_REAL_PLY to run optional external PLY test")
        sc = load_scene(ext_ply, device="cpu", width=640, height=360, max_gaussians=50000)
        self.assertGreater(sc.num_gaussians, 1000)


if __name__ == "__main__":
    unittest.main()
