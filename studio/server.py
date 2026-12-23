"""OpenLensGS Darkroom Studio — Security-Hardened Binary WebSocket + REST Server.

Security defaults:
  - Binds `127.0.0.1` by default (use `--host 0.0.0.0` explicitly to expose on LAN, with warning).
  - Enforces WebSocket Origin validation (localhost/127.0.0.1/[::1] or explicit `--allow-origin`).
  - Supports optional `--token` / `OPENLENS_STUDIO_TOKEN` bearer authentication.
  - Strict scene allowlist: clients can switch only between pre-registered scenes (or paths strictly inside
    explicit `--allow-dir` roots); never exposes raw server absolute paths.
  - Serialized single-worker MP4 export queue (`max_workers=1`) with auto-pruning and isolated `SceneSnapshot`
    so concurrent WebSocket scene switches never corrupt an in-flight MP4 export.

CLI Entrypoint (`openlens-studio`):
  openlens-studio --ply /path/to/any.ply --port 7860
  openlens-studio --demo --port 7860
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import struct
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import imageio.v2 as imageio
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from studio.engine_bridge import RenderState, StudioEngineBridge
from studio.splines import OpticalKeyframe, interpolate_keyframes

STATIC_DIR = Path(__file__).resolve().parent / "static"
EXPORT_DIR = Path(__file__).resolve().parent.parent / "assets" / "studio_exports"
MAX_RETAINED_JOBS = 8
MAX_QUEUED_JOBS = 3


def pack_binary_frame(header: Dict[str, Any], jpeg_bytes: bytes) -> bytes:
    """Zero-base64 binary wire format: [uint32_le hdr_len][UTF-8 JSON header][raw JPEG bytes]."""
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(hdr_bytes)) + hdr_bytes + jpeg_bytes


_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _parse_origin_tuple(val: str) -> Optional[Tuple[str, str, int]]:
    """Parse an Origin strictly into (scheme, lower_hostname, port); reject paths, userinfo, or bad schemes."""
    try:
        parsed = urlparse(val.strip())
    except Exception:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.path not in ("", "/") or parsed.params or parsed.query or parsed.fragment:
        return None
    host = parsed.hostname
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 80 if scheme == "http" else 443
    return (scheme, host.lower(), int(port))


def _parse_host_header(host_header: Optional[str]) -> Optional[Tuple[str, Optional[int]]]:
    """Parse HTTP Host header (supporting IPv4, domain, and IPv6 `[::1]:7860`)."""
    if not host_header or not host_header.strip():
        return None
    raw = host_header.strip()
    if "/" in raw or "@" in raw or "?" in raw or "#" in raw:
        return None
    try:
        parsed = urlparse(f"http://{raw}")
        host = parsed.hostname
        if not host:
            return None
        return (host.lower(), parsed.port)
    except Exception:
        return None


def _is_origin_allowed(origin: Optional[str], host_header: Optional[str], extra_origins: Sequence[str]) -> bool:
    """Strict Origin check for WebSocket upgrades and mutating HTTP POST endpoints.

    - Non-browser clients omitting `Origin` are permitted (protected by `--token` when set).
    - Browser `Origin` headers must parse cleanly as `http(s)://host[:port]` and match either an
      explicitly configured `--allow-origin` entry OR the exact server `Host` + port (allowing
      `localhost` / `127.0.0.1` / `[::1]` equivalence ONLY when the port matches!).
    """
    if not origin:
        return True
    orig_t = _parse_origin_tuple(origin)
    if orig_t is None:
        return False
    orig_scheme, orig_host, orig_port = orig_t

    for allowed in extra_origins:
        allowed_t = _parse_origin_tuple(allowed)
        if allowed_t is not None and orig_t == allowed_t:
            return True

    host_parsed = _parse_host_header(host_header)
    if host_parsed is None:
        return False
    h_host, h_port = host_parsed
    if h_port is not None:
        if orig_port != h_port:
            return False
    else:
        # Host header omitted port -> default HTTP/HTTPS ports only
        if orig_port not in (80, 443):
            return False

    if orig_host == h_host:
        return True
    if orig_host in _LOOPBACK_HOSTS and h_host in _LOOPBACK_HOSTS:
        return True
    return False


class ExportJobManager:
    """Serialized (`max_workers=1`), bounded, scene-isolated H.264 MP4 keyframe reel exporter."""

    def __init__(self, bridge: StudioEngineBridge):
        self.bridge = bridge
        self.jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="openlens-export")
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    def _prune_old_jobs_locked(self) -> None:
        while len(self.jobs) > MAX_RETAINED_JOBS:
            old_id, old_job = next(iter(self.jobs.items()))
            if old_job["status"] in ("queued", "running"):
                break
            self.jobs.pop(old_id, None)
            fp = EXPORT_DIR / old_job["filename"]
            fp.unlink(missing_ok=True)

    def start_export(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        kfs = [OpticalKeyframe.from_dict(k) for k in payload.get("keyframes", [])]
        if len(kfs) < 2:
            raise ValueError("Need at least 2 keyframes to export an MP4 reel")
        fps = max(15, min(60, int(payload.get("fps", 60))))
        duration_s = max(1.0, min(60.0, float(payload.get("duration_s", 6.0))))
        width = max(480, min(1920, int(payload.get("width", 1280)) // 2 * 2))
        height = max(270, min(1080, int(payload.get("height", 720)) // 2 * 2))
        tier = str(payload.get("tier", self.bridge.default_tier))
        if tier not in ("eco", "balanced", "cinema"):
            tier = self.bridge.default_tier
        tonemap = str(payload.get("tonemap", "aces"))
        easing = str(payload.get("easing", "smoothstep"))
        loop = bool(payload.get("loop", False))
        scene_id = str(payload.get("scene_id", self.bridge.active_scene_id))
        if scene_id not in self.bridge.registered_scenes:
            raise KeyError(f"Unknown scene_id: {scene_id}")

        # Pin an immutable snapshot BEFORE reserving an export queue slot so load failures never leak slots!
        snapshot = self.bridge.get_scene_snapshot(scene_id)

        with self.lock:
            active_cnt = sum(1 for j in self.jobs.values() if j["status"] in ("queued", "running"))
            if active_cnt >= MAX_QUEUED_JOBS:
                raise RuntimeError(f"Export queue full ({MAX_QUEUED_JOBS} active/queued jobs). Try again shortly.")

            job_id = uuid.uuid4().hex[:10]
            num_frames = max(2, int(round(fps * duration_s)))
            safe_sid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in scene_id)[:40]
            out_name = f"openlens_reel_{safe_sid}_{job_id}.mp4"
            out_path = EXPORT_DIR / out_name
            job = {
                "job_id": job_id,
                "status": "queued",
                "frame": 0,
                "total_frames": num_frames,
                "progress": 0.0,
                "filename": out_name,
                "url": f"/api/exports/{out_name}",
                "error": None,
                "started_at": time.time(),
                "elapsed_s": 0.0,
                "tier": tier,
                "fps": fps,
            }
            self.jobs[job_id] = job
            self._prune_old_jobs_locked()

        def _worker():
            t0 = time.time()
            with self.lock:
                job["status"] = "running"
            try:
                traj = interpolate_keyframes(kfs, num_frames=num_frames, easing=easing, loop=loop)
                writer = imageio.get_writer(
                    str(out_path),
                    fps=fps,
                    codec="libx264",
                    quality=None,
                    macro_block_size=1,
                    ffmpeg_params=["-crf", "17", "-movflags", "+faststart"],
                )
                try:
                    for idx, kf in enumerate(traj):
                        st = RenderState(
                            scene_id=snapshot.scene_id,
                            width=width,
                            height=height,
                            yaw_deg=kf.yaw_deg,
                            pitch_deg=kf.pitch_deg,
                            dolly=kf.dolly,
                            pan_x=kf.pan_x,
                            pan_y=kf.pan_y,
                            lens_preset=kf.lens_preset,
                            focal_mm=kf.focal_mm,
                            focus_dist=kf.focus_dist,
                            f_number=kf.f_number,
                            iris_blades=kf.iris_blades,
                            exposure=kf.exposure,
                            tonemap=tonemap,
                            tier=tier,
                            split_mode=kf.split_mode,
                            split_left=kf.split_left,
                            split_right=kf.split_right,
                            split_pos=kf.split_pos,
                            progressive=False,
                            reset_progressive=True,
                        )
                        rgb_t, _ = self.bridge.render_frame_tensor(
                            st, refine_step=False, output_dtype="uint8", snapshot=snapshot
                        )
                        u8 = rgb_t.detach().cpu().numpy()
                        writer.append_data(u8)
                        with self.lock:
                            job["frame"] = idx + 1
                            job["progress"] = round((idx + 1) / float(num_frames), 4)
                            job["elapsed_s"] = round(time.time() - t0, 2)
                finally:
                    writer.close()
                with self.lock:
                    job["status"] = "done"
                    job["progress"] = 1.0
                    job["elapsed_s"] = round(time.time() - t0, 2)
            except Exception as exc:
                with self.lock:
                    job["status"] = "error"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["elapsed_s"] = round(time.time() - t0, 2)

        try:
            self.executor.submit(_worker)
        except Exception as exc:
            with self.lock:
                job["status"] = "error"
                job["error"] = f"{type(exc).__name__}: {exc}"
            raise
        return dict(job)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            j = self.jobs.get(job_id)
            return dict(j) if j is not None else None


def create_app(
    bridge: StudioEngineBridge,
    auth_token: Optional[str] = None,
    allow_origins: Optional[Sequence[str]] = None,
) -> Starlette:
    exporter = ExportJobManager(bridge)
    extra_origins = list(allow_origins or [])

    def _check_http_auth(request: Request) -> Optional[JSONResponse]:
        if not auth_token:
            return None
        hdr = request.headers.get("authorization", "")
        qtok = request.query_params.get("token", "")
        cand = hdr[7:].strip() if hdr.lower().startswith("bearer ") else qtok
        if not secrets.compare_digest(cand, auth_token):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return None

    def _check_http_origin(request: Request) -> Optional[JSONResponse]:
        origin = request.headers.get("origin")
        host_hdr = request.headers.get("host")
        if not _is_origin_allowed(origin, host_hdr, extra_origins):
            return JSONResponse({"error": "Forbidden origin"}, status_code=403)
        return None

    async def index(_request: Request):
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    async def api_health(_request: Request):
        return JSONResponse({
            "status": "ok",
            "gpu": bridge.gpu_info(),
            "default_tier": bridge.default_tier,
            "active_scene": bridge.scene_summary(),
        })

    async def api_info(request: Request):
        if (err := _check_http_auth(request)) is not None:
            return err
        return JSONResponse({
            "version": "0.1.0",
            "gpu": bridge.gpu_info(),
            "default_tier": bridge.default_tier,
            "allow_custom_paths": bridge.allow_custom_paths,
            "active_scene": bridge.scene_summary(),
            "scenes": bridge.list_scenes(),
            "lenses": bridge.list_lenses(),
            "iris_options": [0, 5, 6, 7, 9],
            "tiers": [
                {"id": "eco", "label": "Eco", "desc": "L=10 half-res defocused slabs, S=16 — fastest interactive tier"},
                {"id": "balanced", "label": "Balanced", "desc": "L=12 adaptive slabs, S=24 + full RGB LoCA"},
                {"id": "cinema", "label": "Cinema", "desc": "L=16 full-res slabs, S=64 anisotropic SVD reference quality"},
            ],
        })

    async def api_load_scene(request: Request):
        if (err := _check_http_origin(request)) is not None:
            return err
        if (err := _check_http_auth(request)) is not None:
            return err
        body = await request.json()
        try:
            if body.get("path"):
                summary = await asyncio.to_thread(
                    bridge.load_custom_scene,
                    body["path"],
                    body.get("colmap"),
                    body.get("cam_idx"),
                    True,
                    bool(body.get("set_default", False)),
                )
            elif body.get("scene_id"):
                summary = await asyncio.to_thread(
                    bridge.load_scene_snapshot_summary,
                    body["scene_id"],
                    bool(body.get("set_default", False)),
                )
            else:
                return JSONResponse({"error": "Provide scene_id or allowlisted path"}, status_code=400)
            return JSONResponse({"ok": True, "active_scene": summary, "scenes": bridge.list_scenes()})
        except PermissionError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=403)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=400)

    async def api_preview_spline(request: Request):
        if (err := _check_http_origin(request)) is not None:
            return err
        if (err := _check_http_auth(request)) is not None:
            return err
        body = await request.json()
        try:
            kfs = [OpticalKeyframe.from_dict(k) for k in body.get("keyframes", [])]
            num_frames = max(2, min(240, int(body.get("num_frames", 75))))
            easing = str(body.get("easing", "smoothstep"))
            loop = bool(body.get("loop", False))
            traj = interpolate_keyframes(kfs, num_frames=num_frames, easing=easing, loop=loop)
            return JSONResponse({"frames": [f.to_dict() for f in traj]})
        except Exception as exc:
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)

    async def api_export(request: Request):
        if (err := _check_http_origin(request)) is not None:
            return err
        if (err := _check_http_auth(request)) is not None:
            return err
        body = await request.json()
        try:
            job = exporter.start_export(body)
            return JSONResponse(job)
        except PermissionError as exc:
            return JSONResponse({"error": str(exc)}, status_code=403)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=429)
        except Exception as exc:
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)

    async def api_export_status(request: Request):
        if (err := _check_http_auth(request)) is not None:
            return err
        job_id = request.path_params["job_id"]
        job = exporter.get_job(job_id)
        if job is None:
            return JSONResponse({"error": "Job not found"}, status_code=404)
        return JSONResponse(job)

    async def api_export_file(request: Request):
        if (err := _check_http_auth(request)) is not None:
            return err
        fname = Path(request.path_params["filename"]).name
        fp = EXPORT_DIR / fname
        if not fp.exists():
            return JSONResponse({"error": "File not found"}, status_code=404)
        return FileResponse(str(fp), media_type="video/mp4", filename=fname)

    async def ws_stream(ws: WebSocket):
        origin = ws.headers.get("origin")
        host_hdr = ws.headers.get("host")
        if not _is_origin_allowed(origin, host_hdr, extra_origins):
            await ws.close(code=1008, reason="Forbidden origin")
            return
        if auth_token:
            qtok = ws.query_params.get("token", "")
            hdr = ws.headers.get("authorization", "")
            cand = hdr[7:].strip() if hdr.lower().startswith("bearer ") else qtok
            if not secrets.compare_digest(cand, auth_token):
                await ws.close(code=1008, reason="Unauthorized")
                return

        await ws.accept()
        session_id = uuid.uuid4().hex[:10]
        session_scene_id = bridge.active_scene_id
        cur_state = RenderState(
            scene_id=session_scene_id,
            tier=bridge.default_tier,
            focus_dist=bridge.default_focus_dist,
            exposure=bridge.default_exposure,
            lens_preset=bridge.active_scene_meta.get("default_lens", "canon_ef50_f18"),
        )
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type", "render")

                if mtype == "ping":
                    await ws.send_text(json.dumps({"type": "pong", "ts": msg.get("ts")}))
                    continue

                if mtype == "load_scene":
                    try:
                        if msg.get("path"):
                            summary = await asyncio.to_thread(
                                bridge.load_custom_scene, msg["path"], None, None, True, False
                            )
                        else:
                            summary = await asyncio.to_thread(
                                bridge.load_scene_snapshot_summary, msg["scene_id"], False
                            )
                        session_scene_id = summary["scene_id"]
                        cur_state.scene_id = session_scene_id
                        cur_state.focus_dist = summary["default_focus_dist"]
                        cur_state.exposure = summary["default_exposure"]
                        cur_state.lens_preset = summary["default_lens"]
                        cur_state.yaw_deg = 0.0
                        cur_state.pitch_deg = 0.0
                        cur_state.dolly = 1.0
                        cur_state.pan_x = 0.0
                        cur_state.pan_y = 0.0
                        cur_state.reset_progressive = True
                        await ws.send_text(json.dumps({"type": "scene_loaded", "active_scene": summary}))
                        jpg, meta = await asyncio.to_thread(
                            bridge.render_frame_jpeg, cur_state, False, None, session_scene_id, session_id
                        )
                        await ws.send_bytes(pack_binary_frame(meta, jpg))
                    except Exception as exc:
                        await ws.send_text(json.dumps({"type": "error", "error": f"{type(exc).__name__}: {exc}"}))
                    continue

                if mtype == "focus_pick":
                    u = max(0.0, min(1.0, float(msg.get("u", 0.5))))
                    v = max(0.0, min(1.0, float(msg.get("v", 0.5))))
                    payload_state = msg.get("state") if isinstance(msg.get("state"), dict) else {}
                    req_sid = str(msg.get("scene_id") or payload_state.get("scene_id") or session_scene_id)
                    if payload_state:
                        cur_state = RenderState.from_dict(payload_state, base=cur_state)
                    cur_state.scene_id = req_sid
                    try:
                        z_u = await asyncio.to_thread(
                            bridge.probe_focus_depth, cur_state, u, v, None, req_sid
                        )
                        session_scene_id = req_sid
                        cur_state.focus_dist = max(0.08, min(2000.0, float(z_u)))
                        cur_state.reset_progressive = True
                        await ws.send_text(json.dumps({
                            "type": "focus_picked",
                            "u": u,
                            "v": v,
                            "scene_id": session_scene_id,
                            "focus_dist": round(cur_state.focus_dist, 4),
                        }))
                        jpg, meta = await asyncio.to_thread(
                            bridge.render_frame_jpeg, cur_state, False, None, session_scene_id, session_id
                        )
                        await ws.send_bytes(pack_binary_frame(meta, jpg))
                    except Exception as exc:
                        cur_state.scene_id = session_scene_id
                        await ws.send_text(json.dumps({"type": "error", "error": f"{type(exc).__name__}: {exc}"}))
                    continue

                if mtype in ("render", "refine"):
                    refine = (mtype == "refine")
                    payload = msg.get("state", msg)
                    req_sid = str(msg.get("scene_id") or (payload.get("scene_id") if isinstance(payload, dict) else "") or session_scene_id)
                    cur_state = RenderState.from_dict(payload, base=cur_state)
                    cur_state.scene_id = req_sid
                    cur_state.reset_progressive = not refine
                    try:
                        jpg, meta = await asyncio.to_thread(
                            bridge.render_frame_jpeg, cur_state, refine, None, req_sid, session_id
                        )
                        session_scene_id = req_sid
                        meta["seq"] = msg.get("seq", 0)
                        await ws.send_bytes(pack_binary_frame(meta, jpg))
                    except Exception as exc:
                        cur_state.scene_id = session_scene_id
                        await ws.send_text(json.dumps({"type": "error", "error": f"{type(exc).__name__}: {exc}"}))
                    continue
        except WebSocketDisconnect:
            return
        finally:
            bridge.drop_session(session_id)

    routes = [
        Route("/", index),
        Route("/api/health", api_health),
        Route("/api/info", api_info),
        Route("/api/scene", api_load_scene, methods=["POST"]),
        Route("/api/preview_spline", api_preview_spline, methods=["POST"]),
        Route("/api/export", api_export, methods=["POST"]),
        Route("/api/export/{job_id}", api_export_status),
        Route("/api/exports/{filename}", api_export_file),
        WebSocketRoute("/ws", ws_stream),
    ]
    return Starlette(routes=routes)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OpenLensGS — Real-Time 3D Physical Lens Simulator Darkroom Studio")
    p.add_argument("--ply", type=str, default=None, help="Path to a local 3DGS .ply or .pt scene")
    p.add_argument("--colmap", type=str, default=None, help="Optional COLMAP directory for initial camera poses")
    p.add_argument("--cam-idx", type=int, default=None, help="Optional initial camera index")
    p.add_argument("--demo", action="store_true", help="Launch in demo mode (built-in procedural scene + OPENLENS_DEMO_DIR)")
    p.add_argument("--allow-dir", action="append", default=[], help="Allowlist directory for runtime scene loading (repeatable)")
    p.add_argument("--trust-checkpoint", action="store_true", help="Opt-in to loading untrusted legacy .pt pickle checkpoints")
    p.add_argument("--host", type=str, default="127.0.0.1", help="Server bind host (default: 127.0.0.1 localhost)")
    p.add_argument("--port", type=int, default=7860, help="Server port (default: 7860)")
    p.add_argument("--token", type=str, default=None, help="Optional auth token (or set OPENLENS_STUDIO_TOKEN)")
    p.add_argument("--allow-origin", action="append", default=[], help="Additional allowed WebSocket Origin(s)")
    p.add_argument("--device", type=str, default="cuda:0", help="CUDA device (default: cuda:0)")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"[OpenLensGS Studio WARNING] Binding non-localhost host '{args.host}'. "
            "Set --token to protect remote access!",
            flush=True,
        )
    auth_token = args.token or os.environ.get("OPENLENS_STUDIO_TOKEN") or None
    bridge = StudioEngineBridge(
        ply_path=args.ply,
        demo_mode=args.demo or (args.ply is None),
        device_str=args.device,
        colmap_dir=args.colmap,
        cam_idx=args.cam_idx,
        allow_dirs=args.allow_dir,
        trust_checkpoint=args.trust_checkpoint,
    )
    app = create_app(bridge, auth_token=auth_token, allow_origins=args.allow_origin)
    print(
        f"[OpenLensGS Studio] http://{args.host}:{args.port} | "
        f"GPU={bridge.gpu_info()['name']} | default_tier={bridge.default_tier} | "
        f"scene={bridge.active_scene_id} ({bridge.num_gaussians:,} Gaussians)",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
