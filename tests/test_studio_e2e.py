"""Hardened End-to-End Automated Test Suite for OpenLensGS Darkroom Studio (`unittest` & `pytest` compatible).

Runs 100% self-contained in any external environment (zero external `.ply` datasets required!) using the
built-in offline procedural 3DGS demo scene and temporary synthetic `.ply` files, verifying:
  1. Keyframe Catmull-Rom spline math (shortest-arc yaw unwrap, diopter focus, log f-stop & focal zoom).
  2. Strict CLI security defaults (`127.0.0.1`, `trust_checkpoint=False`) and strict Origin validation
     (rejects cross-origin, wrong port, suffix spoofing, bad schemes, wildcard `*`, and HTTP POST CSRF).
  3. Symlink escape rejection in BOTH `discover_demo_scenes` and `StudioEngineBridge` (including TOCTOU swap)
     plus leak-free export queue handling when snapshot loading fails.
  4. True dual-session WebSocket scene isolation: Session B switching scenes NEVER affects Session A's
     subsequent live `render` or `focus_pick` results!
  5. Full live Studio E2E on CUDA: all 8 optical presets with real inter-lens pixel differences, click-to-focus,
     split-curtain pixel assertions, all 3 tiers + progressive spp growth, and 60 FPS H.264 MP4 decode.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from plyfile import PlyData, PlyElement
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from studio.demo_scenes import LENS_CARDS, discover_demo_scenes
from studio.engine_bridge import StudioEngineBridge
from studio.server import EXPORT_DIR, ExportJobManager, _is_origin_allowed, build_arg_parser, create_app
from studio.splines import OpticalKeyframe, interpolate_keyframes


def unpack_binary_frame(raw: bytes):
    hdr_len = struct.unpack("<I", raw[:4])[0]
    hdr = json.loads(raw[4:4 + hdr_len].decode("utf-8"))
    jpg = raw[4 + hdr_len:]
    arr = np.frombuffer(jpg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None and img.ndim == 3 and img.shape[2] == 3, "Invalid JPEG payload"
    return hdr, img


def _write_distinct_synthetic_ply(path: Path, center_z: float = 6.5, color_rgb=(0.05, 0.95, 0.95), n_pts: int = 800) -> None:
    """Write a compact valid standard 3DGS .ply wall at a distinct depth & color for dual-session isolation tests."""
    rng = np.random.default_rng(123)
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ]
    verts = np.zeros(n_pts, dtype=dtype)
    verts["x"] = rng.uniform(-1.6, 1.6, size=n_pts).astype(np.float32)
    verts["y"] = rng.uniform(-1.0, 1.0, size=n_pts).astype(np.float32)
    verts["z"] = rng.uniform(center_z - 0.08, center_z + 0.08, size=n_pts).astype(np.float32)
    c0 = 0.28209479177387814
    verts["f_dc_0"] = (color_rgb[0] - 0.5) / c0
    verts["f_dc_1"] = (color_rgb[1] - 0.5) / c0
    verts["f_dc_2"] = (color_rgb[2] - 0.5) / c0
    verts["opacity"] = 3.5  # sigmoid(3.5) ~ 0.97
    log_s = np.log(0.11).astype(np.float32)
    verts["scale_0"] = log_s
    verts["scale_1"] = log_s
    verts["scale_2"] = log_s
    verts["rot_0"] = 1.0
    PlyData([PlyElement.describe(verts, "vertex")], text=False).write(str(path))


class TestOpenLensStudio(unittest.TestCase):
    def test_01_spline_math(self):
        kfs = [
            OpticalKeyframe(t=0.0, yaw_deg=170.0, focus_dist=1.0, f_number=1.4, focal_mm=35.0),
            OpticalKeyframe(t=1.0, yaw_deg=-170.0, focus_dist=4.0, f_number=5.6, focal_mm=140.0),
        ]
        traj = interpolate_keyframes(kfs, num_frames=11, easing="linear")
        self.assertEqual(len(traj), 11)
        self.assertAlmostEqual(traj[5].yaw_deg, 180.0, places=3)
        self.assertAlmostEqual(traj[5].focus_dist, 1.6, places=3)
        self.assertAlmostEqual(traj[5].f_number, 2.8, places=3)
        self.assertAlmostEqual(traj[5].focal_mm, 70.0, places=3)

    def test_02_cli_security_defaults_and_origin_parser(self):
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.host, "127.0.0.1", "Server must default to localhost 127.0.0.1")
        self.assertFalse(args.trust_checkpoint, "trust_checkpoint must default to False")

        # Strict Origin checks (matching Host + port, loopback aliases ONLY on same port)
        self.assertTrue(_is_origin_allowed("http://127.0.0.1:7860", "127.0.0.1:7860", []))
        self.assertTrue(_is_origin_allowed("http://localhost:7860", "127.0.0.1:7860", []))
        self.assertTrue(_is_origin_allowed("http://[::1]:7860", "[::1]:7860", []))
        self.assertTrue(_is_origin_allowed("https://studio.example.org:8443", "127.0.0.1:7860", ["https://studio.example.org:8443"]))
        # Reject wrong port, suffix spoofing, userinfo, non-http schemes, and wildcard "*"
        self.assertFalse(_is_origin_allowed("http://127.0.0.1:3000", "127.0.0.1:7860", []))
        self.assertFalse(_is_origin_allowed("http://localhost:9999", "127.0.0.1:7860", []))
        self.assertFalse(_is_origin_allowed("http://127.0.0.1.evil.com:7860", "127.0.0.1:7860", []))
        self.assertFalse(_is_origin_allowed("https://evil.example.com", "127.0.0.1:7860", ["*"]))
        self.assertFalse(_is_origin_allowed("file://localhost", "127.0.0.1:7860", []))
        self.assertFalse(_is_origin_allowed("http://user@127.0.0.1:7860", "127.0.0.1:7860", []))
        self.assertFalse(_is_origin_allowed("https://studio.example.org:8444", "127.0.0.1:7860", ["https://studio.example.org:8443"]))

    def test_03_symlink_escape_http_post_origin_and_export_queue_hygiene(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            allowed_dir = root / "allowed"
            outside_dir = root / "outside"
            allowed_dir.mkdir()
            outside_dir.mkdir()

            inside_ply = allowed_dir / "legit_scene.ply"
            secret_ply = outside_dir / "secret_scene.ply"
            _write_distinct_synthetic_ply(inside_ply, center_z=6.0, n_pts=64)
            _write_distinct_synthetic_ply(secret_ply, center_z=6.0, n_pts=64)
            escape_link = allowed_dir / "escape_link.ply"
            os.symlink(secret_ply, escape_link)

            # 1. Auto-discovery MUST skip symlink escaping allowed_dir!
            old_env = os.environ.pop("OPENLENS_DEMO_DIR", None)
            try:
                discovered = discover_demo_scenes(extra_dirs=[allowed_dir])
                discovered_paths = [s["path"] for s in discovered if s.get("path")]
                self.assertIn(str(inside_ply.resolve()), discovered_paths)
                self.assertNotIn(str(secret_ply.resolve()), discovered_paths)
                self.assertNotIn(str(escape_link), discovered_paths)

                # 2. Bridge allowlist MUST reject symlink escape at registration & at TOCTOU load time
                bridge = StudioEngineBridge(demo_mode=True, device_str="cpu", allow_dirs=[allowed_dir])
                with self.assertRaises(PermissionError):
                    bridge.load_custom_scene(str(escape_link), enforce_allowlist=True)

                # Simulate TOCTOU swap: registered entry points to symlink escaping allowed_dir
                bridge.registered_scenes["toctou_escape"] = {
                    "id": "toctou_escape", "name": "toctou", "kind": "file",
                    "path": str(escape_link), "filename": "escape_link.ply",
                }
                with self.assertRaises(PermissionError):
                    bridge.get_scene_snapshot("toctou_escape")

                # 3. Export queue MUST NOT leak slots when snapshot load fails!
                mgr = ExportJobManager(bridge)
                bad_payload = {
                    "scene_id": "toctou_escape",
                    "fps": 30, "duration_s": 1.0,
                    "keyframes": [{"t": 0.0}, {"t": 1.0}],
                }
                for _ in range(5):
                    with self.assertRaises(PermissionError):
                        mgr.start_export(bad_payload)
                active_cnt = sum(1 for j in mgr.jobs.values() if j["status"] in ("queued", "running"))
                self.assertEqual(active_cnt, 0, f"Export queue leaked {active_cnt} slot(s) on failed snapshot load!")

                # 4. Mutating HTTP POST endpoints MUST reject cross-origin and wrong-port Origin with 403!
                app = create_app(bridge, auth_token="sec-tok")
                auth = {"Authorization": "Bearer sec-tok"}
                with TestClient(app, base_url="http://127.0.0.1:7860") as client:
                    for bad_origin in ("https://evil.example.com", "http://127.0.0.1:3000", "http://127.0.0.1.evil.com:7860"):
                        hdrs = {**auth, "Origin": bad_origin}
                        self.assertEqual(
                            client.post("/api/scene", json={"scene_id": "synthetic_bokeh_demo"}, headers=hdrs).status_code,
                            403, f"/api/scene must reject Origin={bad_origin}",
                        )
                        self.assertEqual(
                            client.post("/api/preview_spline", json={"keyframes": [{"t": 0.0}, {"t": 1.0}]}, headers=hdrs).status_code,
                            403, f"/api/preview_spline must reject Origin={bad_origin}",
                        )
                        self.assertEqual(
                            client.post("/api/export", json={"keyframes": [{"t": 0.0}, {"t": 1.0}]}, headers=hdrs).status_code,
                            403, f"/api/export must reject Origin={bad_origin}",
                        )
                    # Symlink escape via HTTP POST /api/scene with valid Origin -> 403
                    good_hdrs = {**auth, "Origin": "http://127.0.0.1:7860"}
                    self.assertEqual(
                        client.post("/api/scene", json={"path": str(escape_link)}, headers=good_hdrs).status_code,
                        403,
                    )
                    # Same-origin valid POST works cleanly
                    r_ok = client.post(
                        "/api/preview_spline",
                        json={"num_frames": 5, "keyframes": [{"t": 0.0}, {"t": 1.0}]},
                        headers=good_hdrs,
                    )
                    self.assertEqual(r_ok.status_code, 200)
            finally:
                if old_env is not None:
                    os.environ["OPENLENS_DEMO_DIR"] = old_env

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for dual-session isolation test")
    def test_04_dual_session_scene_isolation_e2e(self):
        """Regression test: Session B switching scenes MUST NOT affect Session A's render or focus_pick!"""
        with tempfile.TemporaryDirectory() as td:
            allowed_dir = Path(td) / "scenes"
            allowed_dir.mkdir()
            scene2_ply = allowed_dir / "cyan_far_wall.ply"
            _write_distinct_synthetic_ply(scene2_ply, center_z=6.8, color_rgb=(0.05, 0.95, 0.95), n_pts=900)

            old_env = os.environ.pop("OPENLENS_DEMO_DIR", None)
            try:
                bridge = StudioEngineBridge(demo_mode=True, device_str="cuda:0", allow_dirs=[allowed_dir])
            finally:
                if old_env is not None:
                    os.environ["OPENLENS_DEMO_DIR"] = old_env

            # Explicitly start default on built-in synthetic_bokeh_demo
            bridge.load_scene_by_id("synthetic_bokeh_demo")
            scene1_id = "synthetic_bokeh_demo"
            scene2_id = next(s["id"] for s in bridge.list_scenes() if s["id"] != scene1_id)

            app = create_app(bridge, auth_token="dual-tok")
            ws_hdrs = {"Host": "127.0.0.1:7860", "Origin": "http://127.0.0.1:7860"}
            with TestClient(app, base_url="http://127.0.0.1:7860") as client:
                with client.websocket_connect("/ws?token=dual-tok", headers=ws_hdrs) as ws_a, \
                     client.websocket_connect("/ws?token=dual-tok", headers=ws_hdrs) as ws_b:
                    base_st = {
                        "width": 384, "height": 216,
                        "lens_preset": "canon_ef50_f18", "focal_mm": 50.0,
                        "f_number": 2.8, "exposure": 1.0, "tier": "eco",
                        "split_mode": "single", "progressive": False,
                    }

                    # Session A renders & probes Scene 1 (synthetic_bokeh_demo)
                    ws_a.send_text(json.dumps({"type": "render", "seq": 1, "state": base_st}))
                    hdr_a0, img_a0 = unpack_binary_frame(ws_a.receive_bytes())
                    self.assertEqual(hdr_a0["scene_id"], scene1_id)

                    ws_a.send_text(json.dumps({"type": "focus_pick", "u": 0.5, "v": 0.5}))
                    pick_a0 = json.loads(ws_a.receive_text())
                    self.assertEqual(pick_a0["type"], "focus_picked")
                    self.assertEqual(pick_a0["scene_id"], scene1_id)
                    _, _ = unpack_binary_frame(ws_a.receive_bytes())

                    # Session B switches to Scene 2 (cyan_far_wall.ply)
                    ws_b.send_text(json.dumps({"type": "load_scene", "scene_id": scene2_id}))
                    loaded_b = json.loads(ws_b.receive_text())
                    self.assertEqual(loaded_b["type"], "scene_loaded")
                    self.assertEqual(loaded_b["active_scene"]["scene_id"], scene2_id)
                    hdr_b0, img_b0 = unpack_binary_frame(ws_b.receive_bytes())
                    self.assertEqual(hdr_b0["scene_id"], scene2_id)

                    ws_b.send_text(json.dumps({"type": "render", "seq": 2, "state": base_st}))
                    hdr_b1, img_b1 = unpack_binary_frame(ws_b.receive_bytes())
                    self.assertEqual(hdr_b1["scene_id"], scene2_id)

                    ws_b.send_text(json.dumps({"type": "focus_pick", "u": 0.5, "v": 0.5}))
                    pick_b0 = json.loads(ws_b.receive_text())
                    self.assertEqual(pick_b0["scene_id"], scene2_id)
                    _, _ = unpack_binary_frame(ws_b.receive_bytes())

                    # CRITICAL: Session A (without re-specifying scene_id!) MUST STILL render & probe Scene 1!
                    ws_a.send_text(json.dumps({"type": "render", "seq": 3, "state": base_st}))
                    hdr_a1, img_a1 = unpack_binary_frame(ws_a.receive_bytes())
                    self.assertEqual(hdr_a1["scene_id"], scene1_id, "Session B clobbered Session A's scene_id!")
                    diff_a_self = float(np.abs(img_a1.astype(np.float32) - img_a0.astype(np.float32)).mean())
                    diff_a_vs_b = float(np.abs(img_a1.astype(np.float32) - img_b1.astype(np.float32)).mean())
                    self.assertLess(diff_a_self, 1.5, f"Session A image drifted after Session B switch: {diff_a_self}")
                    self.assertGreater(diff_a_vs_b, 12.0, f"Session A and Session B must show distinct scenes: {diff_a_vs_b}")

                    ws_a.send_text(json.dumps({"type": "focus_pick", "u": 0.5, "v": 0.5}))
                    pick_a1 = json.loads(ws_a.receive_text())
                    self.assertEqual(pick_a1["scene_id"], scene1_id)
                    self.assertAlmostEqual(pick_a1["focus_dist"], pick_a0["focus_dist"], delta=0.05)
                    _, _ = unpack_binary_frame(ws_a.receive_bytes())

                    # And Session B MUST STILL stay on Scene 2!
                    ws_b.send_text(json.dumps({"type": "render", "seq": 4, "state": base_st}))
                    hdr_b2, _ = unpack_binary_frame(ws_b.receive_bytes())
                    self.assertEqual(hdr_b2["scene_id"], scene2_id)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for live Studio E2E test")
    def test_05_offline_synthetic_studio_security_and_e2e(self):
        # Force zero external demo directories to guarantee 100% offline external portability!
        old_env = os.environ.pop("OPENLENS_DEMO_DIR", None)
        try:
            bridge = StudioEngineBridge(demo_mode=True, device_str="cuda:0")
        finally:
            if old_env is not None:
                os.environ["OPENLENS_DEMO_DIR"] = old_env

        app = create_app(bridge, auth_token="secret-test-tok")
        auth = {"Authorization": "Bearer secret-test-tok", "Origin": "http://127.0.0.1:7860"}

        with TestClient(app, base_url="http://127.0.0.1:7860") as client:
            # 1. Auth enforcement
            self.assertEqual(client.get("/api/info").status_code, 401)
            self.assertEqual(client.get("/api/health").status_code, 200)
            info = client.get("/api/info", headers=auth).json()
            self.assertEqual(len(info["lenses"]), 8)
            self.assertGreaterEqual(len(info["scenes"]), 1)
            self.assertGreater(info["active_scene"]["num_gaussians"], 1000)

            # 2. Zero absolute server path leakage in /api/info
            raw_info = json.dumps(info)
            self.assertNotIn("/mnt/", raw_info)
            self.assertNotIn("path", info["active_scene"])

            # 3. Path traversal / arbitrary server path MUST be rejected (HTTP 403)
            for bad_path in ["/etc/passwd", "../pyproject.toml", "/tmp/evil.ply"]:
                r_bad = client.post("/api/scene", json={"path": bad_path}, headers=auth)
                self.assertEqual(r_bad.status_code, 403, f"Expected 403 for {bad_path}, got {r_bad.status_code}")

            # 4. Cross-origin and wrong-port WebSocket upgrade MUST be rejected
            for bad_orig in ("https://evil.example.com", "http://127.0.0.1:3000"):
                with self.assertRaises(WebSocketDisconnect):
                    with client.websocket_connect(
                        "/ws?token=secret-test-tok",
                        headers={"Host": "127.0.0.1:7860", "Origin": bad_orig},
                    ):
                        pass

            # 5. Missing-token WebSocket MUST be rejected
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect(
                    "/ws",
                    headers={"Host": "127.0.0.1:7860", "Origin": "http://127.0.0.1:7860"},
                ):
                    pass

            # 6. Index HTML & spline preview endpoint
            html = client.get("/")
            self.assertEqual(html.status_code, 200)
            self.assertIn("OpenLensGS", html.text)
            sp = client.post("/api/preview_spline", headers=auth, json={
                "num_frames": 15,
                "keyframes": [
                    {"t": 0.0, "yaw_deg": -5.0, "focus_dist": 1.5},
                    {"t": 1.0, "yaw_deg": 5.0, "focus_dist": 4.0},
                ],
            })
            self.assertEqual(sp.status_code, 200)
            self.assertEqual(len(sp.json()["frames"]), 15)

            # 7. Authorized Binary WebSocket Streaming
            with client.websocket_connect(
                "/ws?token=secret-test-tok",
                headers={"Host": "127.0.0.1:7860", "Origin": "http://127.0.0.1:7860"},
            ) as ws:
                z_def = info["active_scene"]["default_focus_dist"]
                base_state = {
                    "width": 512, "height": 288,
                    "lens_preset": "canon_ef50_f18",
                    "focal_mm": 50.0, "focus_dist": z_def,
                    "f_number": 1.8, "iris_blades": 0,
                    "exposure": 1.0, "tier": "balanced",
                    "split_mode": "single", "progressive": True,
                }

                # 7a. WS arbitrary path rejection returns clean error without crashing socket
                ws.send_text(json.dumps({"type": "load_scene", "path": "/etc/passwd"}))
                err_msg = json.loads(ws.receive_text())
                self.assertEqual(err_msg["type"], "error")

                # 7b. Verify ALL 8 optical presets render cleanly AND differ measurably in pixels!
                imgs_by_lens = {}
                for card in LENS_CARDS:
                    st = dict(
                        base_state,
                        lens_preset=card["id"],
                        focal_mm=card["focal_mm"],
                        f_number=card["default_f"],
                        iris_blades=card["default_blades"],
                    )
                    ws.send_text(json.dumps({"type": "render", "seq": 1, "state": st}))
                    hdr, img = unpack_binary_frame(ws.receive_bytes())
                    self.assertEqual(img.shape[:2], (288, 512))
                    self.assertGreater(hdr["server_fps"], 0.0)
                    self.assertGreater(float(img.std()), 5.0, f"Blank image for {card['id']}")
                    imgs_by_lens[card["id"]] = img.astype(np.float32) / 255.0

                diff_petzval = float(np.abs(imgs_by_lens["canon_ef50_f18"] - imgs_by_lens["petzval_85_swirly"]).mean())
                diff_macro = float(np.abs(imgs_by_lens["canon_rf35_f18_macro"] - imgs_by_lens["canon_ef100_f28_macro"]).mean())
                self.assertGreater(diff_petzval, 0.01, f"Expected real optical difference, got {diff_petzval}")
                self.assertGreater(diff_macro, 0.01, f"Expected real focal difference, got {diff_macro}")

                # 7c. Click-to-focus depth probe
                ws.send_text(json.dumps({"type": "focus_pick", "u": 0.5, "v": 0.5, "state": base_state}))
                pick_msg = json.loads(ws.receive_text())
                self.assertEqual(pick_msg["type"], "focus_picked")
                self.assertTrue(0.05 < pick_msg["focus_dist"] < 2000.0)
                _, img_pick = unpack_binary_frame(ws.receive_bytes())
                self.assertEqual(img_pick.shape[:2], (288, 512))

                # 7d. Split-curtain pixel verification: left half matches pinhole, right half differs (defocused)!
                st_pin = dict(base_state, focus_dist=z_def * 2.2, f_number=1.4, split_mode="split", split_left="pinhole", split_right="pinhole", split_pos=0.5)
                ws.send_text(json.dumps({"type": "render", "seq": 2, "state": st_pin}))
                _, img_pin = unpack_binary_frame(ws.receive_bytes())

                st_split = dict(base_state, focus_dist=z_def * 2.2, f_number=1.4, split_mode="split", split_left="pinhole", split_right="openlens", split_pos=0.5)
                ws.send_text(json.dumps({"type": "render", "seq": 3, "state": st_split}))
                hdr_sp, img_sp = unpack_binary_frame(ws.receive_bytes())
                self.assertGreater(hdr_sp["cuda_ms"], 0.0)
                left_diff = float(np.abs(img_sp[:, :240].astype(np.float32) - img_pin[:, :240].astype(np.float32)).mean())
                right_diff = float(np.abs(img_sp[:, 272:].astype(np.float32) - img_pin[:, 272:].astype(np.float32)).mean())
                self.assertLess(left_diff, 3.0, f"Split left half should match pinhole, diff={left_diff}")
                self.assertGreater(right_diff, 4.0, f"Split right half should differ from pinhole (defocused), diff={right_diff}")

                # 7e. All 3 tiers + progressive spp growth
                for tier in ("eco", "balanced", "cinema"):
                    st_t = dict(base_state, tier=tier, progressive=True)
                    ws.send_text(json.dumps({"type": "render", "seq": 4, "state": st_t}))
                    hdr0, _ = unpack_binary_frame(ws.receive_bytes())
                    self.assertEqual(hdr0["tier"], tier)
                    if tier != "cinema":
                        ws.send_text(json.dumps({"type": "refine", "seq": 5, "state": st_t}))
                        hdr1, _ = unpack_binary_frame(ws.receive_bytes())
                        self.assertGreater(hdr1["spp"], hdr0["spp"])

            # 8. 60 FPS H.264 MP4 export + decode verification (respects explicit `eco` tier!)
            resp = client.post("/api/export", headers=auth, json={
                "scene_id": info["active_scene"]["scene_id"],
                "fps": 60, "duration_s": 1.0, "width": 512, "height": 288, "tier": "eco",
                "keyframes": [
                    {"t": 0.0, "yaw_deg": -5.0, "focus_dist": z_def * 0.7, "f_number": 1.4, "focal_mm": 50.0, "lens_preset": "canon_ef50_f18"},
                    {"t": 1.0, "yaw_deg": 5.0, "focus_dist": z_def * 1.8, "f_number": 2.0, "focal_mm": 75.0, "lens_preset": "petzval_85_swirly"},
                ],
            })
            self.assertEqual(resp.status_code, 200, resp.text)
            job_id = resp.json()["job_id"]
            deadline = time.time() + 120.0
            st_job = {}
            while time.time() < deadline:
                st_job = client.get(f"/api/export/{job_id}", headers=auth).json()
                if st_job["status"] in ("done", "error"):
                    break
                time.sleep(0.15)
            self.assertEqual(st_job.get("status"), "done", f"Export failed: {st_job}")
            self.assertEqual(st_job.get("tier"), "eco")
            self.assertEqual(st_job.get("fps"), 60)
            dl = client.get(st_job["url"], headers=auth)
            self.assertEqual(dl.status_code, 200)
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tf:
                tf.write(dl.content)
                tf.flush()
                rdr = imageio.get_reader(tf.name)
                meta = rdr.get_meta_data()
                fr0 = rdr.get_data(0)
                rdr.close()
                self.assertEqual(fr0.shape[:2], (288, 512))
                self.assertAlmostEqual(float(meta.get("fps", 0)), 60.0, places=0)
            # Clean up exported smoke test MP4
            (EXPORT_DIR / st_job["filename"]).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
