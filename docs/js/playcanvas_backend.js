// PlayCanvas Engine 2.25.0 WebGL2 backend for OpenLensGS (Route B).
// Handles .sog / .ply / .splat loading, dynamic SH3, Mip-Splatting AA, Web Worker sorting,
// depth-slab slicing via gsplatModifyVS, pinhole RGB & expected-depth render targets, and Click-to-Focus probing.

import * as pc from "../vendor/playcanvas.min.mjs";
import { PC_GSPLAT_MODIFY_VS } from "./shaders.js";

function halfToFloat(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function norm3(v) {
  const n = Math.hypot(v[0], v[1], v[2]) || 1.0;
  return [v[0] / n, v[1] / n, v[2] / n];
}

function estimateAutoCameraFromCenters(centers) {
  const n = centers ? Math.floor(centers.length / 3) : 0;
  if (n < 32) {
    return {
      eye: [0, 0, -4],
      target: [0, 0, 0],
      up: [0, -1, 0],
      orbitRadius: 4.0,
      defaultFocusDepth: 4.0,
      focusMin: 0.3,
      focusMax: 20.0,
      sceneToMm: 500.0,
    };
  }
  const step = Math.max(1, Math.floor(n / 8000));
  const xs = [], ys = [], zs = [];
  for (let i = 0; i < n; i += step) {
    const x = centers[i * 3 + 0];
    const y = centers[i * 3 + 1];
    const z = centers[i * 3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    xs.push(x); ys.push(y); zs.push(z);
  }
  xs.sort((a, b) => a - b);
  ys.sort((a, b) => a - b);
  zs.sort((a, b) => a - b);
  const q = (arr, f) => arr[Math.min(arr.length - 1, Math.max(0, Math.floor(arr.length * f)))];
  const center = [q(xs, 0.5), q(ys, 0.5), q(zs, 0.5)];
  const ex = Math.max(q(xs, 0.85) - q(xs, 0.15), 0.1);
  const ey = Math.max(q(ys, 0.85) - q(ys, 0.15), 0.1);
  const ez = Math.max(q(zs, 0.85) - q(zs, 0.15), 0.1);
  const diag = Math.max(Math.hypot(ex, ey, ez), 0.3);
  const orbitRadius = diag * 1.15;
  const up = [0, -1, 0];
  const eye = [center[0] + orbitRadius * 0.4, center[1] - orbitRadius * 0.15, center[2] - orbitRadius * 0.9];
  const d = Math.hypot(eye[0] - center[0], eye[1] - center[1], eye[2] - center[2]);
  return {
    eye,
    target: center,
    up,
    orbitRadius: d,
    defaultFocusDepth: d,
    focusMin: Math.max(0.15, d * 0.2),
    focusMax: d * 3.5,
    sceneToMm: Math.min(4000.0, Math.max(50.0, 2000.0 / Math.max(d, 0.1))),
  };
}

export class PlayCanvasBackend {
  constructor(canvas) {
    this.canvas = canvas;

    this.app = new pc.Application(canvas, {
      graphicsDeviceOptions: {
        antialias: false,
        alpha: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: true,
        powerPreference: "high-performance",
        preferWebGl2: true,
      },
    });
    this.app.autoRender = false;
    this.app.setCanvasFillMode(pc.FILLMODE_NONE);
    this.app.setCanvasResolution(pc.RESOLUTION_FIXED, 1280, 720);
    this.app.start();

    this.device = this.app.graphicsDevice;
    this.gl = this.device.gl;

    // Linear passthrough: OpenLensOpticalPass performs final ACES/Reinhard/Linear tone-mapping
    this.app.scene.gammaCorrection = pc.GAMMA_NONE;
    this.app.scene.toneMapping = pc.TONEMAP_NONE;

    const extDebug = this.gl.getExtension("WEBGL_debug_renderer_info");
    this.gpuName = extDebug
      ? this.gl.getParameter(extDebug.UNMASKED_RENDERER_WEBGL)
      : this.gl.getParameter(this.gl.RENDERER);

    this.hasHalfFbo = Boolean(this.device.extColorBufferHalfFloat || this.device.extColorBufferFloat);
    this.hasFloatFbo = Boolean(this.device.extColorBufferFloat);
    this.rtFormat = this.hasHalfFbo ? pc.PIXELFORMAT_RGBA16F : pc.PIXELFORMAT_RGBA8;

    // Dedicated camera entity used strictly for offscreen slab & pinhole rendering
    this.cameraEntity = new pc.Entity("OpenLensCamera");
    this.cameraEntity.addComponent("camera", {
      clearColor: new pc.Color(0, 0, 0, 0),
      nearClip: 0.05,
      farClip: 5000.0,
      fov: 45,
      toneMapping: pc.TONEMAP_NONE,
    });
    this.cameraEntity.camera.clearColorBuffer = true;
    this.cameraEntity.camera.clearDepthBuffer = false;
    this.cameraEntity.camera.layers = [pc.LAYERID_WORLD];
    this.app.root.addChild(this.cameraEntity);

    this.splatEntity = null;
    this.currentAsset = null;
    this.currentMeta = null;
    this.currentInstance = null;
    this.currentObjectUrl = null;
    this.centers = null;
    this.numSplats = 0;

    this.rtW = 0;
    this.rtH = 0;
    this.rtPadW = 0;
    this.rtPadH = 0;
    this.slabRT = null;
    this.pinholeRgbRT = null;
    this.pinholeDepthRT = null;

    this.slabEdges = new Float32Array(32);
    this.slabInvZmm = new Float32Array(32);
    this._sampleZ = new Float32Array(48000);
    this._mvMat = new pc.Mat4();
    this._eyeVec = new pc.Vec3();
    this._tgtVec = new pc.Vec3();
    this._upVec = new pc.Vec3();

    this.sortVersion = 0;
    this.renderedSortVersion = -1;
    this.lastSlabKey = null;
    this.onSortUpdated = null;
  }

  _destroyRts() {
    if (this.slabRT) { this.slabRT.colorBuffer.destroy(); this.slabRT.destroy(); this.slabRT = null; }
    if (this.pinholeRgbRT) { this.pinholeRgbRT.colorBuffer.destroy(); this.pinholeRgbRT.destroy(); this.pinholeRgbRT = null; }
    if (this.pinholeDepthRT) { this.pinholeDepthRT.colorBuffer.destroy(); this.pinholeDepthRT.destroy(); this.pinholeDepthRT = null; }
  }

  _createColorRT(name, w, h) {
    const tex = new pc.Texture(this.device, {
      name,
      width: w,
      height: h,
      format: this.rtFormat,
      mipmaps: false,
      minFilter: pc.FILTER_LINEAR,
      magFilter: pc.FILTER_LINEAR,
      addressU: pc.ADDRESS_CLAMP_TO_EDGE,
      addressV: pc.ADDRESS_CLAMP_TO_EDGE,
    });
    return new pc.RenderTarget({
      name: `${name}_RT`,
      colorBuffer: tex,
      depth: false,
      stencil: false,
      samples: 1,
    });
  }

  ensureRenderTargets(W, H, padW, padH) {
    if (this.rtW === W && this.rtH === H && this.rtPadW === padW && this.rtPadH === padH && this.slabRT) {
      return;
    }
    this._destroyRts();
    this.rtW = W;
    this.rtH = H;
    this.rtPadW = padW;
    this.rtPadH = padH;
    this.canvas.width = W;
    this.canvas.height = H;
    this.app.setCanvasResolution(pc.RESOLUTION_FIXED, W, H);
    this.slabRT = this._createColorRT("OpenLensSlab", padW, padH);
    this.pinholeRgbRT = this._createColorRT("OpenLensPinholeRgb", W, H);
    this.pinholeDepthRT = this._createColorRT("OpenLensPinholeDepth", W, H);
    this.lastSlabKey = null;
  }

  _unloadCurrentScene() {
    if (this.splatEntity) {
      this.splatEntity.destroy();
      this.splatEntity = null;
    }
    if (this.currentAsset) {
      this.app.assets.remove(this.currentAsset);
      this.currentAsset.unload();
      this.currentAsset = null;
    }
    if (this.currentObjectUrl) {
      URL.revokeObjectURL(this.currentObjectUrl);
      this.currentObjectUrl = null;
    }
    this.currentInstance = null;
    this.centers = null;
    this.numSplats = 0;
    this.lastSlabKey = null;
    this.renderedSortVersion = -1;
  }

  loadScene(url, filename, metaOverride = null, onProgress = null) {
    return new Promise((resolve, reject) => {
      this._unloadCurrentScene();

      const asset = new pc.Asset(filename, "gsplat", { url, filename });
      if (onProgress) {
        asset.on("progress", (received, length) => {
          if (length > 0) onProgress(received, length);
        });
      }
      asset.once("error", (err) => {
        reject(new Error(typeof err === "string" ? err : err?.message || `Failed to load ${filename}`));
      });
      asset.once("load", () => {
        try {
          this.currentAsset = asset;
          const res = asset.resource;
          this.centers = res?.centers ? new Float32Array(res.centers) : null;
          this.numSplats = res?.numSplats || (this.centers ? Math.floor(this.centers.length / 3) : 0);

          const ent = new pc.Entity(filename);
          ent.addComponent("gsplat", {
            asset,
            unified: false,
          });
          this.app.root.addChild(ent);
          this.splatEntity = ent;

          const inst = ent.gsplat.instance;
          this.currentInstance = inst;
          if (inst?.material) {
            const chunks = inst.material.getShaderChunks(pc.SHADERLANGUAGE_GLSL);
            chunks.set("gsplatModifyVS", PC_GSPLAT_MODIFY_VS);
            inst.material.setDefine("GSPLAT_AA", "1");
            inst.material.setParameter("uSlabZMin", 0.05);
            inst.material.setParameter("uSlabZMax", 1e6);
            inst.material.setParameter("uDepthMode", 0);
            inst.material.setParameter("uOpenLensModelView", this._mvMat.data);
            inst.material.update();
          }

          if (inst?.sorter) {
            inst.sorter.on("updated", () => {
              this.sortVersion++;
              if (this.onSortUpdated) this.onSortUpdated();
            });
          }

          const hasMetaCam = metaOverride && Array.isArray(metaOverride.eye) && Array.isArray(metaOverride.target);
          const auto = hasMetaCam ? null : estimateAutoCameraFromCenters(this.centers);
          const meta = {
            id: metaOverride?.id || `local_${Date.now()}`,
            title: metaOverride?.title || filename,
            subtitle: metaOverride?.subtitle || `PlayCanvas · ${(this.numSplats / 1000).toFixed(0)}k splats`,
            count: this.numSplats,
            shBands: metaOverride?.sh_bands ?? res?.shBands ?? 3,
            isLinearHdr: Boolean(metaOverride?.is_linear_hdr ?? false),
            eye: hasMetaCam ? metaOverride.eye : auto.eye,
            target: hasMetaCam ? metaOverride.target : auto.target,
            up: metaOverride?.up || auto.up,
            orbitRadius: metaOverride?.orbit_radius || auto.orbitRadius,
            defaultFocusDepth: metaOverride?.default_focus_depth || auto.defaultFocusDepth,
            focusMin: metaOverride?.focus_min || auto.focusMin,
            focusMax: metaOverride?.focus_max || auto.focusMax,
            sceneToMm: metaOverride?.scene_to_mm || auto.sceneToMm,
            focalMm: metaOverride?.focal_mm || 38.0,
            defaultLens: metaOverride?.default_lens || "canon_ef50_f18",
            defaultFNumber: metaOverride?.default_f_number || 1.8,
            exposure: metaOverride?.exposure ?? 1.0,
          };
          this.currentMeta = meta;
          this.lastSlabKey = null;
          this.sortVersion++;
          resolve(meta);
        } catch (err) {
          reject(err);
        }
      });

      this.app.assets.add(asset);
      this.app.assets.load(asset);
    });
  }

  async loadLocalFile(file) {
    const url = URL.createObjectURL(file);
    try {
      const meta = await this.loadScene(url, file.name, null, null);
      this.currentObjectUrl = url;
      return meta;
    } catch (err) {
      URL.revokeObjectURL(url);
      throw err;
    }
  }

  _computeDepthSlabs(eye, target, up, L, focusDepth, sceneToMm, fRefPx, focalMm, fNumber, arsinhSigma = 6.0) {
    const centers = this.centers;
    const total = centers ? Math.floor(centers.length / 3) : 0;
    const invS2Mm = 1.0 / Math.max(sceneToMm, 1e-3);
    const defaultInvZmm = 1.0 / Math.max(focusDepth * sceneToMm, 50.0);

    if (total === 0) {
      this.slabEdges[0] = 0.05;
      for (let l = 0; l < L; l++) {
        this.slabEdges[l + 1] = l === L - 1 ? 1e6 : 0.5 * Math.pow(1.6, l);
        this.slabInvZmm[l] = defaultInvZmm;
      }
      return;
    }

    // Forward vector pointing from eye into scene
    const fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
    const fn = Math.hypot(fx, fy, fz) || 1.0;
    const r0 = fx / fn, r1 = fy / fn, r2 = fz / fn;
    const ex = eye[0], ey = eye[1], ez = eye[2];

    const maxSamples = this._sampleZ.length;
    const stride = Math.max(1, Math.floor(total / maxSamples));
    let nS = 0;
    for (let i = 0; i < total && nS < maxSamples; i += stride) {
      const i3 = i * 3;
      const z = (centers[i3] - ex) * r0 + (centers[i3 + 1] - ey) * r1 + (centers[i3 + 2] - ez) * r2;
      if (z > 0.05 && Number.isFinite(z)) {
        this._sampleZ[nS++] = z;
      }
    }

    if (nS < L * 2) {
      this.slabEdges[0] = 0.05;
      for (let l = 0; l < L; l++) {
        this.slabEdges[l + 1] = l === L - 1 ? 1e6 : 0.5 * Math.pow(1.6, l);
        this.slabInvZmm[l] = defaultInvZmm;
      }
      return;
    }

    const zs = this._sampleZ.subarray(0, nS);
    zs.sort();

    // Hybrid robust 2.5%..97.5% arsinh-CoC + 50% equal-count quantile stratification
    const invZf = 1.0 / Math.max(focusDepth, 0.05);
    const AMm = focalMm / (2.0 * Math.max(fNumber, 0.5));
    const cocScale = fRefPx * (AMm * invS2Mm);
    const invSig = 1.0 / Math.max(arsinhSigma, 1e-3);
    const cocClip = 96.0;
    const clampCoc = (z) => Math.max(-cocClip, Math.min(cocClip, cocScale * (invZf - 1.0 / z)));

    const cLo = clampCoc(zs[Math.floor(nS * 0.025)]);
    const cHi = Math.max(cLo + 1e-3, clampCoc(zs[Math.floor(nS * 0.975)]));
    const pLo = Math.asinh(cLo * invSig);
    const pHi = Math.max(pLo + 1e-4, Math.asinh(cHi * invSig));
    const dPsi = (pHi - pLo) / Math.max(L, 1);

    this.slabEdges[0] = 0.05;
    let prevIdx = 0;
    for (let l = 0; l < L; l++) {
      let nextIdx = nS;
      if (l < L - 1) {
        const pEdge = pLo + (l + 1) * dPsi;
        const cEdge = Math.sinh(pEdge) / invSig;
        const invZEdge = invZf - cEdge / Math.max(cocScale, 1e-6);
        let arsinhIdx = nS;
        if (invZEdge > 1e-5) {
          const zEdge = 1.0 / invZEdge;
          let lo = prevIdx, hi = nS;
          while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            if (zs[mid] < zEdge) lo = mid + 1;
            else hi = mid;
          }
          arsinhIdx = lo;
        }
        const quantIdx = Math.round(((l + 1) * nS) / L);
        const minStep = Math.max(1, Math.floor(nS * 0.02));
        const maxAllowed = Math.max(prevIdx + minStep, nS - (L - 1 - l) * minStep);
        nextIdx = Math.max(prevIdx + minStep, Math.min(maxAllowed, Math.round(0.5 * arsinhIdx + 0.5 * quantIdx)));
        this.slabEdges[l + 1] = Math.max(this.slabEdges[l] + 1e-3, zs[Math.min(nS - 1, nextIdx)]);
      } else {
        this.slabEdges[L] = 1e6;
      }

      const cnt = Math.max(0, nextIdx - prevIdx);
      if (cnt > 0) {
        const step = Math.max(1, Math.floor(cnt / 64));
        let sumInvZ = 0.0;
        let kCnt = 0;
        for (let k = prevIdx; k < nextIdx; k += step) {
          sumInvZ += 1.0 / zs[k];
          kCnt++;
        }
        this.slabInvZmm[l] = (sumInvZ / Math.max(kCnt, 1)) * invS2Mm;
      } else {
        this.slabInvZmm[l] = defaultInvZmm;
      }
      prevIdx = nextIdx;
    }
  }

  _applyCamera(eye, target, up, fovDeg) {
    this._eyeVec.set(eye[0], eye[1], eye[2]);
    this._tgtVec.set(target[0], target[1], target[2]);
    const u = norm3(up);
    this._upVec.set(u[0], u[1], u[2]);
    this.cameraEntity.setPosition(this._eyeVec);
    this.cameraEntity.lookAt(this._tgtVec, this._upVec);
    this.cameraEntity.camera.fov = fovDeg;
    this.cameraEntity.camera.camera.setProjectionMatrix(null); // force rebuild on next render
  }

  _unbindAllTextures() {
    const gl = this.gl;
    const prev = gl.getParameter(gl.ACTIVE_TEXTURE);
    for (let i = 0; i < 16; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    }
    gl.activeTexture(prev);
    // Sync PlayCanvas's internal textureUnit cache so it never skips a rebind
    if (Array.isArray(this.device.textureUnits)) {
      for (const u of this.device.textureUnits) {
        if (Array.isArray(u)) u.fill(null);
      }
    }
  }

  renderSlabsAndPinhole(state, camPose, tier, opticalPass) {
    const inst = this.currentInstance;
    const mat = inst?.material;
    if (!inst || !mat || !this.currentMeta) {
      return { didRaster: false, slabMs: 0, slabKey: "", numSlabs: tier.L };
    }

    const W = state.width;
    const H = state.height;
    this.ensureRenderTargets(W, H, opticalPass.padW, opticalPass.padH);

    const { eye, target, up } = camPose;
    const fRefPx = W * (state.focalMm / 36.0);
    const camKey = `${eye.map((v) => v.toFixed(4)).join(",")}|${target.map((v) => v.toFixed(4)).join(",")}|${up.map((v) => v.toFixed(3)).join(",")}`;
    const slabKey = [
      this.currentMeta.id, this.numSplats, camKey,
      W, H, tier.L,
      state.focalMm.toFixed(2),
      state.focusDepth.toFixed(4),
      this.sortVersion,
    ].join("|");

    if (slabKey === this.lastSlabKey) {
      return { didRaster: false, slabMs: 0, slabKey, numSlabs: tier.L };
    }

    const t0 = performance.now();
    this._computeDepthSlabs(
      eye, target, up, tier.L,
      state.focusDepth, this.currentMeta.sceneToMm,
      fRefPx, state.focalMm, state.fNumber, 6.0
    );

    const cam = this.cameraEntity.camera;
    const fovPadDeg = (2.0 * Math.atan((0.5 * opticalPass.padH) / fRefPx) * 180.0) / Math.PI;
    const fovPinDeg = (2.0 * Math.atan((0.5 * H) / fRefPx) * 180.0) / Math.PI;

    // Set camera pose & compute exact modelView matrix for gsplatModifyVS
    this._eyeVec.set(eye[0], eye[1], eye[2]);
    this._tgtVec.set(target[0], target[1], target[2]);
    const u = norm3(up);
    this._upVec.set(u[0], u[1], u[2]);
    this.cameraEntity.setPosition(this._eyeVec);
    this.cameraEntity.lookAt(this._tgtVec, this._upVec);

    const viewMat = this._mvMat;
    viewMat.copy(this.cameraEntity.getWorldTransform()).invert();
    viewMat.mul2(viewMat, this.splatEntity.getWorldTransform());
    mat.setParameter("uOpenLensModelView", viewMat.data);

    // 1. Render L depth slabs (padded FOV) -> copy each into TEXTURE_2D_ARRAY layer l
    cam.fov = fovPadDeg;
    cam.aspectRatio = opticalPass.padW / opticalPass.padH;
    cam.aspectRatioMode = pc.ASPECT_MANUAL;
    cam.renderTarget = this.slabRT;
    mat.setParameter("uDepthMode", 0);

    for (let l = 0; l < tier.L; l++) {
      this._unbindAllTextures();
      mat.setParameter("uSlabZMin", this.slabEdges[l]);
      mat.setParameter("uSlabZMax", this.slabEdges[l + 1]);
      this.app.render();
      const srcFbo = this.slabRT.impl?._glFrameBuffer;
      if (srcFbo) opticalPass.copySlabLayer(srcFbo, l);
    }
    opticalPass.generateSlabMipmaps();

    // 2. Render Pinhole RGB (exact FOV)
    this._unbindAllTextures();
    cam.fov = fovPinDeg;
    cam.aspectRatio = W / H;
    mat.setParameter("uSlabZMin", 0.05);
    mat.setParameter("uSlabZMax", 1e6);
    mat.setParameter("uDepthMode", 0);
    cam.renderTarget = this.pinholeRgbRT;
    this.app.render();

    // 3. Render Pinhole Expected Depth (exact FOV: r = sum(w*z), g = sum(w))
    this._unbindAllTextures();
    mat.setParameter("uDepthMode", 1);
    cam.renderTarget = this.pinholeDepthRT;
    this.app.render();

    // Restore default render target binding
    cam.renderTarget = null;
    mat.setParameter("uDepthMode", 0);

    const slabMs = performance.now() - t0;
    this.lastSlabKey = slabKey;
    this.renderedSortVersion = this.sortVersion;
    return { didRaster: true, slabMs, slabKey, numSlabs: tier.L };
  }

  getPinholeGlTextures() {
    return {
      rgb: this.pinholeRgbRT?.colorBuffer?.impl?._glTexture || null,
      depth: this.pinholeDepthRT?.colorBuffer?.impl?._glTexture || null,
    };
  }

  probeDepth(uNorm, vNorm) {
    if (!this.currentMeta || !this.pinholeDepthRT || !this.hasHalfFbo) {
      return this.currentMeta ? this.currentMeta.defaultFocusDepth : 2.0;
    }
    const fbo = this.pinholeDepthRT.impl?._glFrameBuffer;
    if (!fbo) return this.currentMeta.defaultFocusDepth;
    const gl = this.gl;
    const W = this.rtW;
    const H = this.rtH;
    const cx = Math.max(2, Math.min(W - 3, Math.round(uNorm * (W - 1))));
    const cy = Math.max(2, Math.min(H - 3, Math.round((1.0 - vNorm) * (H - 1))));
    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const buf = new Float32Array(25 * 4);
    let ok = false;
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      const readType = gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_TYPE);
      if (readType === gl.FLOAT || this.hasFloatFbo) {
        gl.readPixels(cx - 2, cy - 2, 5, 5, gl.RGBA, gl.FLOAT, buf);
        ok = gl.getError() === gl.NO_ERROR;
      }
      if (!ok) {
        const hbuf = new Uint16Array(25 * 4);
        gl.readPixels(cx - 2, cy - 2, 5, 5, gl.RGBA, gl.HALF_FLOAT, hbuf);
        if (gl.getError() === gl.NO_ERROR) {
          for (let i = 0; i < hbuf.length; i++) buf[i] = halfToFloat(hbuf[i]);
          ok = true;
        }
      }
    } catch {
      ok = false;
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
    }
    if (!ok) return this.currentMeta.defaultFocusDepth;
    const depths = [];
    for (let i = 0; i < 25; i++) {
      const zSum = buf[i * 4 + 0];
      const aSum = buf[i * 4 + 1];
      if (aSum > 0.05 && Number.isFinite(zSum / aSum)) {
        depths.push(zSum / aSum);
      }
    }
    if (depths.length === 0) return this.currentMeta.defaultFocusDepth;
    depths.sort((a, b) => a - b);
    return depths[Math.floor(depths.length / 2)];
  }
}
