"""Self-contained CUDA engine, progressive, split-curtain, and input-validation tests (ZERO hardcoded paths)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from openlens_gs import (
    OpenLensEngine,
    ProgressiveAccumulator,
    RenderConfig,
    create_synthetic_demo_scene,
    recommend_tier,
)
from openlens_gs.lenses import list_lenses


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class TestCudaEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        cls.engine = OpenLensEngine(device=cls.device)
        cls.scene = create_synthetic_demo_scene(
            num_gaussians=16000, seed=42, device=cls.device, width=640, height=360, linear_hdr=True
        )
        cls.engine.set_scene(cls.scene)

    def test_recommend_tier(self):
        self.assertIn(recommend_tier(self.device), ("eco", "balanced"))

    def test_cuda_bounds_validation(self):
        cam = self.scene.default_camera
        assert cam is not None
        with self.assertRaises(ValueError):
            self.engine.render(cam, RenderConfig(num_slabs=33))
        with self.assertRaises(ValueError):
            self.engine.render(cam, RenderConfig(num_slabs=0))
        with self.assertRaises(ValueError):
            self.engine.render(cam, RenderConfig(num_samples=129))
        with self.assertRaises(ValueError):
            self.engine.render(cam, RenderConfig(num_samples=0))

    def test_all_tiers_progressive_splits_focus_and_lenses_offline(self):
        cam = self.scene.default_camera
        assert cam is not None

        # 1. Click-to-Focus depth probe (should hit midground subject around ~2.4m!)
        z_probe = self.engine.probe_depth(cam, 0.5, 0.5, focal_mm=50.0)
        self.assertGreater(z_probe, 1.0)
        self.assertLess(z_probe, 5.0)

        # 2. All 3 tiers + float32 / float16 / uint8 output dtypes + VRAM bound
        imgs = {}
        for tier, dtype in (("cinema", "float32"), ("balanced", "float16"), ("eco", "uint8")):
            cfg = RenderConfig(lens_id="canon_ef50_f18", tier=tier, focus_depth=z_probe, output_dtype=dtype)
            self.engine.render(cam, cfg)
            res = self.engine.render(cam, cfg, profile=True)
            self.assertEqual(tuple(res.image.shape), (360, 640, 3))
            if dtype == "uint8":
                self.assertEqual(res.image.dtype, torch.uint8)
                imgs[tier] = res.image.float() / 255.0
            elif dtype == "float16":
                self.assertEqual(res.image.dtype, torch.float16)
                imgs[tier] = res.image.float()
            else:
                self.assertEqual(res.image.dtype, torch.float32)
                imgs[tier] = res.image
            self.assertTrue(torch.isfinite(imgs[tier]).all())
            self.assertLess(res.stats["peak_vram_mb"], 1500.0)
            self.assertNotEqual(res.stats["fps"], 999.0)

        # Balanced & Eco match Cinema closely
        for tier, min_psnr in (("balanced", 34.0), ("eco", 31.0)):
            mse = float(((imgs[tier] - imgs["cinema"]) ** 2).mean().item())
            psnr = -10.0 * np.log10(max(mse, 1e-10))
            self.assertGreater(psnr, min_psnr, f"{tier} vs cinema PSNR {psnr:.2f} dB too low")

        # 3. Progressive accumulator reuses cached slabs & converges cleanly
        acc = ProgressiveAccumulator(self.engine, target_spp=128)
        cfg_eco = RenderConfig(lens_id="petzval_85_swirly", tier="eco", focus_depth=z_probe)
        reused_steps = 0
        while not acc.converged:
            res_p, prog = acc.step(cam, cfg_eco, profile=True)
            if res_p.stats.get("reused_slabs", 0.0) > 0.5:
                reused_steps += 1
        self.assertGreaterEqual(prog["current_spp"], 128)
        self.assertGreaterEqual(reused_steps, 6)
        self.assertTrue(torch.isfinite(res_p.image).all())

        # 4. Split-curtain produces distinct left vs right pixels & combined timing telemetry
        cfg_sp = RenderConfig(lens_id="petzval_85_swirly", tier="eco", f_number=1.8, focus_depth=z_probe)
        sp_pin = self.engine.render_split(cam, cfg_sp, left_mode="pinhole", right_mode="openlens", split_x=0.5, profile=True)
        sp_25d = self.engine.render_split(cam, cfg_sp, left_mode="depth_blur_25d", right_mode="openlens", split_x=0.5, profile=True)
        full_ol = self.engine.render(cam, cfg_sp).image
        self.assertGreater(float((sp_pin.image[:, :300] - full_ol[:, :300]).abs().mean().item()), 1e-3)
        self.assertGreater(float((sp_25d.image[:, :300] - full_ol[:, :300]).abs().mean().item()), 1e-3)
        self.assertGreater(sp_25d.stats["left_cuda_ms"], 0.0)
        self.assertGreater(sp_25d.stats["right_cuda_ms"], 0.0)

        # 5. All 8 iconic lenses render distinctly with polygonal iris
        lens_outputs = {}
        for m in list_lenses():
            r = self.engine.render(
                cam,
                RenderConfig(lens_id=m.lens_id, tier="eco", f_number=max(m.f_number_min, 1.8), iris_blades=6, focus_depth=z_probe),
            )
            self.assertTrue(torch.isfinite(r.image).all(), f"NaN in lens {m.lens_id}")
            self.assertGreater(float(r.image.mean().item()), 0.02, f"Blank render in lens {m.lens_id}")
            lens_outputs[m.lens_id] = r.image
        # Verify lenses produce genuinely distinct optical outputs (e.g. EF50 vs Cooke 2x vs Petzval vs Trioplan)
        self.assertGreater(float((lens_outputs["canon_ef50_f18"] - lens_outputs["cooke_anamorphic_2x"]).abs().mean().item()), 5e-3)
        self.assertGreater(float((lens_outputs["canon_ef50_f18"] - lens_outputs["petzval_85_swirly"]).abs().mean().item()), 5e-3)

    def test_optional_polylens_v2_parity_if_configured(self):
        v2_root = os.environ.get("OPENLENS_V2_ROOT", "").strip()
        hdr_pt = os.environ.get("OPENLENS_HDR_PT", "").strip()
        if not (v2_root and hdr_pt and Path(v2_root).exists() and Path(hdr_pt).exists()):
            self.skipTest("Set OPENLENS_V2_ROOT and OPENLENS_HDR_PT to run optional PolyLens-v2 parity test")
        v2_src = Path(v2_root) / "src"
        if str(v2_src) not in sys.path:
            sys.path.insert(0, str(v2_src))
        lgs_root = os.environ.get("OPENLENS_LENS_GS_ROOT", "").strip()
        if lgs_root:
            for sub in (Path(lgs_root) / "src", Path(lgs_root) / "baselines" / "gsplat_3dgut"):
                if sub.exists() and str(sub) not in sys.path:
                    sys.path.insert(0, str(sub))
        from compound_optics import CompoundLens
        from ply_io import CameraSpec, GaussianSceneData
        from polylens import PolyLensModel
        from polylens_renderer import PolyLensRenderConfig, render_polylens_cuda

        sc = self.engine.load_scene(hdr_pt, width=640, height=360, trust_checkpoint=True)
        cam = sc.default_camera
        assert cam is not None
        focus_d = float(sc.default_focus_depth)
        s2mm = float(sc.scene_to_mm)
        cl = CompoundLens.load_preset("canon_ef50_f18")
        pl_v2, _ = PolyLensModel.fit_from_compound_lens(cl, focus_mm=2000.0, device=self.device)
        sc_v2 = GaussianSceneData(sc.means, sc.quats, sc.scales, sc.opacities, sc.shs, sc.sh_degree)
        cam_v2 = CameraSpec(cam.name, cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, cam.world_to_cam)
        ref_v2, _ = render_polylens_cuda(sc_v2, cam_v2, pl_v2, focus_d, s2mm, PolyLensRenderConfig(num_slabs=16, num_samples=64, linear_hdr=True, tonemap="aces", exposure=0.14))
        res_c = self.engine.render(cam, RenderConfig(lens_id="canon_ef50_f18", tier="cinema", focus_depth=focus_d, scene_to_mm=s2mm, exposure=0.14, focus_breathing=False))
        mse = float(((res_c.image - ref_v2) ** 2).mean().item())
        psnr = -10.0 * np.log10(max(mse, 1e-10))
        self.assertGreater(psnr, 40.0, f"Cinema vs PolyLens-v2 PSNR = {psnr:.2f} dB")
        self.engine.set_scene(self.scene)


class TestGsplatCompatWrappers(unittest.TestCase):
    """Pure-CPU signature compatibility tests for gsplat 1.4/1.5.2 vs 1.5.3 vs 1.6/AccuTile."""

    def test_isect_tiles_compat_dynamic_signatures(self):
        from types import SimpleNamespace
        from openlens_gs.cuda._gsplat_import import isect_tiles_compat

        z = torch.zeros(4)
        idx = torch.zeros(4, dtype=torch.int32)
        seen = {}

        # 1. gsplat 1.4.0 / 1.5.2 style: NO segmented, uses n_cameras / camera_ids
        def isect_v152(means2d, radii, depths, tile_size, tile_width, tile_height, sort=True, packed=False, n_cameras=None, camera_ids=None, gaussian_ids=None):
            seen["v152"] = dict(sort=sort, packed=packed, n_cameras=n_cameras, camera_ids=camera_ids, gaussian_ids=gaussian_ids)
            return idx, idx, idx

        isect_tiles_compat(SimpleNamespace(isect_tiles=isect_v152), z, z, z, 16, 4, 4, 8, idx, idx, conics=z, opacities=z)
        self.assertEqual(seen["v152"]["n_cameras"], 8)
        self.assertIs(seen["v152"]["camera_ids"], idx)

        # 2. gsplat 1.5.3 style: segmented + n_images + image_ids, NO conics/opacities
        def isect_v153(means2d, radii, depths, tile_size, tile_width, tile_height, sort=True, segmented=False, packed=False, n_images=None, image_ids=None, gaussian_ids=None):
            seen["v153"] = dict(segmented=segmented, n_images=n_images, image_ids=image_ids)
            return idx, idx, idx

        isect_tiles_compat(SimpleNamespace(isect_tiles=isect_v153), z, z, z, 16, 4, 4, 8, idx, idx, conics=z, opacities=z)
        self.assertFalse(seen["v153"]["segmented"])
        self.assertEqual(seen["v153"]["n_images"], 8)
        self.assertIs(seen["v153"]["image_ids"], idx)

        # 3. gsplat 1.6 / AccuTile style: segmented + n_images + image_ids + conics + opacities
        def isect_v160(means2d, radii, depths, tile_size, tile_width, tile_height, sort=True, segmented=False, packed=False, n_images=None, image_ids=None, gaussian_ids=None, conics=None, opacities=None):
            seen["v160"] = dict(segmented=segmented, n_images=n_images, conics=conics, opacities=opacities)
            return idx, idx, idx

        isect_tiles_compat(SimpleNamespace(isect_tiles=isect_v160), z, z, z, 16, 4, 4, 8, idx, idx, conics=z, opacities=z)
        self.assertIs(seen["v160"]["conics"], z)
        self.assertIs(seen["v160"]["opacities"], z)


if __name__ == "__main__":
    unittest.main()
