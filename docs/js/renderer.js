// Pure-browser WebGL2 FastPolyLens-v3 Optical Renderer.
// Supports:
//   - Depth-stratified TEXTURE_2D_ARRAY slab rasterization with hardware mipmaps
//   - Progressive zero-rerasterize accumulation (16/24/32 spp -> 128 spp on idle)
//   - Single-pass MRT Pinhole + Expected Depth (Click-to-Focus probe & 2.5D split baseline)
//   - Automatic RGBA16F / RGBA8 fallback so it works on Chrome, Safari, Firefox, Intel/Apple/NVIDIA/SwiftShader

import {
  ACCUM_FS,
  DEPTH25D_FS,
  DISPLAY_FS,
  PINHOLE_DEPTH_FS,
  POLYLENS_FS,
  QUAD_VS,
  SPLAT_FS,
  SPLAT_VS,
} from "./shaders.js";
import { DepthSlabSorter } from "./sorter.js";
import { TEX_WIDTH } from "./loaders.js";

function halfToFloat(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

const TIERS = {
  fast:     { L: 12, S: 16, KRot: 6, guardRatio: 0.14, maxGuard: 112, targetSpp: 96 },
  balanced: { L: 14, S: 24, KRot: 6, guardRatio: 0.16, maxGuard: 128, targetSpp: 144 },
  cinema:   { L: 16, S: 32, KRot: 6, guardRatio: 0.18, maxGuard: 144, targetSpp: 192 },
};

function compileShader(gl, type, src, label) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(`Shader compile error (${label}): ${info}`);
  }
  return s;
}

function linkProgram(gl, vsSrc, fsSrc, label) {
  const p = gl.createProgram();
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc, `${label}_VS`);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc, `${label}_FS`);
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(p);
    gl.deleteProgram(p);
    throw new Error(`Program link error (${label}): ${info}`);
  }
  return p;
}

function createDataTex2D(gl, width, height, data, internalFormat, format, type, filter) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, data);
  return tex;
}

export class OpenLensWebGL2Renderer {
  constructor(canvas, lensLib) {
    this.canvas = canvas;
    this.lensLib = lensLib;
    this.sorter = new DepthSlabSorter();

    const gl = canvas.getContext("webgl2", {
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    if (!gl) {
      throw new Error("WebGL2 is not supported in this browser.");
    }
    this.gl = gl;

    // Detect float render-target extensions cleanly (request EXT_float_blend for float MRT safety)
    const extColorFloat = gl.getExtension("EXT_color_buffer_float");
    const extColorHalf = gl.getExtension("EXT_color_buffer_half_float");
    const extFloatBlend = gl.getExtension("EXT_float_blend");
    const extFloatLin = gl.getExtension("OES_texture_float_linear");
    const extDebugInfo = gl.getExtension("WEBGL_debug_renderer_info");

    this.hasFloatFbo = Boolean(extColorFloat);
    this.hasHalfFbo = Boolean(extColorFloat || extColorHalf);
    this.hasFloatBlend = Boolean(extFloatBlend);
    this.hasFloatLinear = Boolean(extFloatLin);
    this._checkedMipError = false;
    this.gpuName = extDebugInfo
      ? gl.getParameter(extDebugInfo.UNMASKED_RENDERER_WEBGL)
      : gl.getParameter(gl.RENDERER);

    // Choose slab internal format safely
    if (this.hasHalfFbo) {
      this.slabInternalFmt = gl.RGBA16F;
      this.slabFmt = gl.RGBA;
      this.slabType = gl.HALF_FLOAT;
      this.colorInternalFmt = gl.RGBA16F;
      this.colorType = gl.HALF_FLOAT;
    } else {
      this.slabInternalFmt = gl.RGBA8;
      this.slabFmt = gl.RGBA;
      this.slabType = gl.UNSIGNED_BYTE;
      this.colorInternalFmt = gl.RGBA8;
      this.colorType = gl.UNSIGNED_BYTE;
    }

    // Compile programs
    this.progSplat = linkProgram(gl, SPLAT_VS, SPLAT_FS, "Splat");
    this.progPinholeDepth = linkProgram(gl, SPLAT_VS, PINHOLE_DEPTH_FS, "PinholeDepth");
    this.progPolyLens = linkProgram(gl, QUAD_VS, POLYLENS_FS, "PolyLens");
    this.progAccum = linkProgram(gl, QUAD_VS, ACCUM_FS, "Accum");
    this.prog25D = linkProgram(gl, QUAD_VS, DEPTH25D_FS, "Depth25D");
    this.progDisplay = linkProgram(gl, QUAD_VS, DISPLAY_FS, "Display");

    // Static quad geometry
    const quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
    this.quadVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);

    // Fullscreen quad VAO
    this.quadVao = gl.createVertexArray();
    gl.bindVertexArray(this.quadVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    // Instanced splat VAO (indices buffer resized per scene)
    this.idxVbo = gl.createBuffer();
    this.splatVao = gl.createVertexArray();
    gl.bindVertexArray(this.splatVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.idxVbo);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.INT, 0, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);

    // Cache uniform locations
    this.uSplat = this._locs(this.progSplat, [
      "uTex0", "uTex1", "uTex2", "uTex3", "uTexWidth",
      "uViewMat", "uViewport", "uPrincipal", "uFocalPx", "uScaleMult",
    ]);
    this.uPin = this._locs(this.progPinholeDepth, [
      "uTex0", "uTex1", "uTex2", "uTex3", "uTexWidth",
      "uViewMat", "uViewport", "uPrincipal", "uFocalPx", "uScaleMult",
    ]);
    this.uLens = this._locs(this.progPolyLens, [
      "uSlabArray", "uLutR", "uLutG", "uLutB", "uLutDet",
      "uWidth", "uHeight", "uPadW", "uPadH", "uNumSlabs", "uNr", "uS", "uBankOff",
      "uMaxMip", "uHasChroma", "uIrisBlades",
      "uFocalPx", "uPadPrincipal", "uSensorWmm", "uRMaxMm", "uInvZfMm", "uStopScale",
      "uInvSqueeze", "uAnamorphicFlare", "uBubbleBoost", "uCenterSurv", "uVignetteStrength",
      "uSlabInvZmm", "uUvBank", "uBarrel",
    ]);
    this.uAccum = this._locs(this.progAccum, ["uPrev", "uCurr", "uWeight"]);
    this.u25D = this._locs(this.prog25D, [
      "uPinholeRgb", "uPinholeDepth", "uResolution", "uFocalPx",
      "uFocalMm", "uFNumber", "uFocusDepth", "uSceneToMm",
    ]);
    this.uDisp = this._locs(this.progDisplay, [
      "uPinhole", "uDepth25D", "uOpenLens", "uSplitEnabled",
      "uLeftMode", "uRightMode", "uSplitPos", "uTonemapMode", "uIsLinearHdr", "uExposure",
    ]);

    // State
    this.scene = null;
    this.sceneTex = null;
    this.lutTex = null;
    this.currentLutKey = null;
    this.lastSlabKey = null;
    this.lastLensPassKey = null;
    this.last25DKey = null;

    this.fboW = 0;
    this.fboH = 0;
    this.pad = 0;
    this.padW = 0;
    this.padH = 0;
    this.numSlabs = 0;
    this.maxMip = 0;

    this.accumCount = 0;
    this.accumRead = 0;
    this.fboDirty = true;
    this.lastStats = {
      frameMs: 0,
      sortMs: 0,
      slabMs: 0,
      lensMs: 0,
      currentSpp: 0,
      targetSpp: 64,
      numSlabs: 10,
      nVis: 0,
    };

    this._slabFbos = [];
    this._uvBankScratch = new Float32Array(128);
  }

  _locs(prog, names) {
    const out = {};
    for (const n of names) out[n] = this.gl.getUniformLocation(prog, n);
    return out;
  }

  _destroySceneTextures() {
    const gl = this.gl;
    if (!this.sceneTex) return;
    gl.deleteTexture(this.sceneTex.t0);
    gl.deleteTexture(this.sceneTex.t1);
    gl.deleteTexture(this.sceneTex.t2);
    gl.deleteTexture(this.sceneTex.t3);
    this.sceneTex = null;
  }

  uploadScene(scene) {
    const gl = this.gl;
    this._destroySceneTextures();
    this.scene = scene;
    this.sceneTex = {
      t0: createDataTex2D(gl, scene.texW, scene.texH, scene.tex0, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
      t1: createDataTex2D(gl, scene.texW, scene.texH, scene.tex1, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
      t2: createDataTex2D(gl, scene.texW, scene.texH, scene.tex2, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
      t3: createDataTex2D(gl, scene.texW, scene.texH, scene.tex3, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
    };
    gl.bindBuffer(gl.ARRAY_BUFFER, this.idxVbo);
    gl.bufferData(gl.ARRAY_BUFFER, scene.count * 4, gl.DYNAMIC_DRAW);
    this.lastSlabKey = null;
    this.lastLensPassKey = null;
    this.last25DKey = null;
    this.accumCount = 0;
  }

  _destroyFbos() {
    const gl = this.gl;
    for (const f of this._slabFbos) gl.deleteFramebuffer(f);
    this._slabFbos = [];
    if (this.slabTexArray) gl.deleteTexture(this.slabTexArray);
    if (this.pinholeFbo) gl.deleteFramebuffer(this.pinholeFbo);
    if (this.pinholeRgbTex) gl.deleteTexture(this.pinholeRgbTex);
    if (this.pinholeDepthTex) gl.deleteTexture(this.pinholeDepthTex);
    if (this.lensCurrFbo) gl.deleteFramebuffer(this.lensCurrFbo);
    if (this.lensCurrTex) gl.deleteTexture(this.lensCurrTex);
    if (this.depth25DFbo) gl.deleteFramebuffer(this.depth25DFbo);
    if (this.depth25DTex) gl.deleteTexture(this.depth25DTex);
    if (this.accumFbos) {
      this.accumFbos.forEach((f) => gl.deleteFramebuffer(f));
      this.accumTexs.forEach((t) => gl.deleteTexture(t));
    }
    this.slabTexArray = null;
    this.pinholeFbo = null;
    this.accumFbos = null;
  }

  _ensureFbos(W, H, tierName) {
    const tier = TIERS[tierName] || TIERS.balanced;
    const rawPad = Math.min(Math.max(W, H) * tier.guardRatio, tier.maxGuard);
    const pad = Math.ceil(rawPad / 16) * 16;
    const L = tier.L;

    if (this.fboW === W && this.fboH === H && this.pad === pad && this.numSlabs === L && !this.fboDirty) {
      return tier;
    }

    const gl = this.gl;
    this._destroyFbos();
    this.fboW = W;
    this.fboH = H;
    this.pad = pad;
    this.padW = W + 2 * pad;
    this.padH = H + 2 * pad;
    this.numSlabs = L;
    this.maxMip = Math.min(4, Math.floor(Math.log2(Math.min(this.padW, this.padH))));
    this.canvas.width = W;
    this.canvas.height = H;

    // 1. Slab TEXTURE_2D_ARRAY with hardware mipmaps
    const levels = this.maxMip + 1;
    const slabTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, slabTex);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, levels, this.slabInternalFmt, this.padW, this.padH, L);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.slabTexArray = slabTex;

    this._slabFbos = [];
    for (let l = 0; l < L; l++) {
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, slabTex, 0, l);
      this._slabFbos.push(fbo);
    }

    // Check completeness of slab FBO; gracefully drop to RGBA8 if float FBO failed
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE && this.slabInternalFmt !== gl.RGBA8) {
      console.warn("[OpenLensGS] Half-float FBO incomplete; falling back to RGBA8.");
      this.slabInternalFmt = gl.RGBA8;
      this.slabType = gl.UNSIGNED_BYTE;
      this.colorInternalFmt = gl.RGBA8;
      this.colorType = gl.UNSIGNED_BYTE;
      this.hasFloatFbo = false;
      this.hasHalfFbo = false;
      this.fboDirty = true;
      return this._ensureFbos(W, H, tierName);
    }

    // 2. MRT Pinhole RGB + Expected Depth FBO
    // Use RGBA16F (HALF_FLOAT) for depth attachment whenever half-float FBO is available:
    // blending onto RGBA16F works universally without EXT_float_blend and covers depth up to 65504!
    this.pinholeRgbTex = createDataTex2D(gl, W, H, null, this.colorInternalFmt, gl.RGBA, this.colorType, gl.LINEAR);
    const depthIntFmt = this.hasHalfFbo ? gl.RGBA16F : gl.RGBA8;
    const depthType = this.hasHalfFbo ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    this.pinholeDepthTex = createDataTex2D(gl, W, H, null, depthIntFmt, gl.RGBA, depthType, gl.NEAREST);
    this.pinholeFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pinholeFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pinholeRgbTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.pinholeDepthTex, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, null, 0);
      gl.deleteTexture(this.pinholeDepthTex);
      this.pinholeDepthTex = createDataTex2D(gl, W, H, null, this.colorInternalFmt, gl.RGBA, this.colorType, gl.NEAREST);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.pinholeDepthTex, 0);
    }

    // 3. PolyLens current frame + 2.5D baseline + ping-pong progressive accumulation
    this.lensCurrTex = createDataTex2D(gl, W, H, null, this.colorInternalFmt, gl.RGBA, this.colorType, gl.LINEAR);
    this.lensCurrFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.lensCurrFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.lensCurrTex, 0);

    this.depth25DTex = createDataTex2D(gl, W, H, null, this.colorInternalFmt, gl.RGBA, this.colorType, gl.LINEAR);
    this.depth25DFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.depth25DFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.depth25DTex, 0);

    this.accumTexs = [
      createDataTex2D(gl, W, H, null, this.colorInternalFmt, gl.RGBA, this.colorType, gl.LINEAR),
      createDataTex2D(gl, W, H, null, this.colorInternalFmt, gl.RGBA, this.colorType, gl.LINEAR),
    ];
    this.accumFbos = this.accumTexs.map((t) => {
      const f = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      return f;
    });

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.fboDirty = false;
    this.lastSlabKey = null;
    this.lastLensPassKey = null;
    this.last25DKey = null;
    this.accumCount = 0;
    return tier;
  }

  _uploadLut(entry) {
    const gl = this.gl;
    if (this.currentLutKey === entry.key && this.lutTex) return;
    if (this.lutTex) {
      gl.deleteTexture(this.lutTex.r);
      gl.deleteTexture(this.lutTex.g);
      gl.deleteTexture(this.lutTex.b);
      gl.deleteTexture(this.lutTex.det);
    }
    this.lutTex = {
      r: createDataTex2D(gl, entry.nTot, entry.Nr, entry.lutR, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
      g: createDataTex2D(gl, entry.nTot, entry.Nr, entry.lutG, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
      b: createDataTex2D(gl, entry.nTot, entry.Nr, entry.lutB, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
      det: createDataTex2D(gl, entry.nTot, entry.Nr, entry.lutDet, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
    };
    this.currentLutKey = entry.key;
  }

  _bindSceneTextures(locs) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.sceneTex.t0); gl.uniform1i(locs.uTex0, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.sceneTex.t1); gl.uniform1i(locs.uTex1, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.sceneTex.t2); gl.uniform1i(locs.uTex2, 2);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.sceneTex.t3); gl.uniform1i(locs.uTex3, 3);
    gl.uniform1i(locs.uTexWidth, this.scene.texW);
  }

  probeDepth(uNorm, vNorm) {
    if (!this.scene || !this.pinholeFbo || !this.hasHalfFbo) {
      return this.scene ? this.scene.defaultFocusDepth : 2.4;
    }
    const gl = this.gl;
    const W = this.fboW;
    const H = this.fboH;
    const cx = Math.max(2, Math.min(W - 3, Math.round(uNorm * (W - 1))));
    const cy = Math.max(2, Math.min(H - 3, Math.round((1.0 - vNorm) * (H - 1)))); // WebGL bottom-up!
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pinholeFbo);
    gl.readBuffer(gl.COLOR_ATTACHMENT1);
    const buf = new Float32Array(25 * 4);
    let ok = false;
    try {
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
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!ok) return this.scene.defaultFocusDepth;
    const depths = [];
    for (let i = 0; i < 25; i++) {
      const zSum = buf[i * 4 + 0];
      const aSum = buf[i * 4 + 1];
      if (aSum > 0.05 && Number.isFinite(zSum / aSum)) {
        depths.push(zSum / aSum);
      }
    }
    if (depths.length === 0) return this.scene.defaultFocusDepth;
    depths.sort((a, b) => a - b);
    return depths[Math.floor(depths.length / 2)];
  }

  renderFrame(state, viewMat) {
    if (!this.scene || !this.sceneTex) return false;
    const gl = this.gl;
    const tFrame0 = performance.now();
    const tier = this._ensureFbos(state.width, state.height, state.tier);
    const W = this.fboW, H = this.fboH;
    const fRefPx = W * (state.focalMm / 36.0);
    const focusMm = Math.max(state.focusDepth * this.scene.sceneToMm, 50.0);

    // 1. Check if slab sort + rasterization must run (omit fNumber so aperture drags run at 60+ FPS!)
    const vmKey = Array.from(viewMat, (v) => v.toFixed(4)).join(",");
    const slabKey = [
      this.scene.id, this.scene.count, vmKey,
      W, H, tier.L,
      state.focalMm.toFixed(2),
      state.focusDepth.toFixed(4),
    ].join("|");

    const needSlabs = slabKey !== this.lastSlabKey;
    let sortMs = this.lastStats.sortMs;
    let slabMs = this.lastStats.slabMs;
    let nVis = this.lastStats.nVis;

    if (needSlabs) {
      const ts0 = performance.now();
      nVis = this.sorter.sortAndStratify(
        this.scene.xyz,
        this.scene.count,
        viewMat,
        tier.L,
        state.focusDepth,
        this.scene.sceneToMm,
        fRefPx,
        state.focalMm,
        state.fNumber,
        6.0
      );
      sortMs = performance.now() - ts0;

      const tr0 = performance.now();
      if (nVis > 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.idxVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.sorter.sortedIdx.subarray(0, nVis));
      }

      // Note: disable depth test, enable premultiplied front-to-back under-compositing
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.ONE_MINUS_DST_ALPHA, gl.ONE, gl.ONE_MINUS_DST_ALPHA, gl.ONE);
      gl.bindVertexArray(this.splatVao);

      // Render L depth slabs into TEXTURE_2D_ARRAY
      gl.useProgram(this.progSplat);
      this._bindSceneTextures(this.uSplat);
      gl.uniformMatrix4fv(this.uSplat.uViewMat, true, viewMat);
      gl.uniform2f(this.uSplat.uViewport, this.padW, this.padH);
      gl.uniform2f(this.uSplat.uPrincipal, 0.5 * W + this.pad, 0.5 * H + this.pad);
      gl.uniform1f(this.uSplat.uFocalPx, fRefPx);
      gl.uniform1f(this.uSplat.uScaleMult, 1.0);
      gl.viewport(0, 0, this.padW, this.padH);

      for (let l = 0; l < tier.L; l++) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._slabFbos[l]);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        const cnt = this.sorter.slabCount[l];
        if (cnt > 0) {
          const start = this.sorter.slabStart[l];
          gl.bindBuffer(gl.ARRAY_BUFFER, this.idxVbo);
          gl.vertexAttribIPointer(1, 1, gl.INT, 0, start * 4);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, cnt);
        }
      }

      // Generate hardware mipmaps across all L slab layers (with one-time RGBA8 fallback guard)
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.slabTexArray);
      gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
      if (!this._checkedMipError) {
        this._checkedMipError = true;
        const merr = gl.getError();
        if (merr !== gl.NO_ERROR && this.slabInternalFmt !== gl.RGBA8) {
          console.warn("[OpenLensGS] Half-float array generateMipmap failed; falling back to RGBA8.", merr);
          this.slabInternalFmt = gl.RGBA8;
          this.slabType = gl.UNSIGNED_BYTE;
          this.colorInternalFmt = gl.RGBA8;
          this.colorType = gl.UNSIGNED_BYTE;
          this.hasHalfFbo = false;
          this.hasFloatFbo = false;
          this.fboDirty = true;
          return this.renderFrame(state, viewMat);
        }
      }

      // Single-pass MRT Pinhole + Expected Depth (always ready for Click-to-Focus & split curtain!)
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.pinholeFbo);
      gl.viewport(0, 0, W, H);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (nVis > 0) {
        gl.useProgram(this.progPinholeDepth);
        this._bindSceneTextures(this.uPin);
        gl.uniformMatrix4fv(this.uPin.uViewMat, true, viewMat);
        gl.uniform2f(this.uPin.uViewport, W, H);
        gl.uniform2f(this.uPin.uPrincipal, 0.5 * W, 0.5 * H);
        gl.uniform1f(this.uPin.uFocalPx, fRefPx);
        gl.uniform1f(this.uPin.uScaleMult, 1.0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.idxVbo);
        gl.vertexAttribIPointer(1, 1, gl.INT, 0, 0);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, nVis);
      }

      gl.disable(gl.BLEND);
      gl.bindVertexArray(null);
      slabMs = performance.now() - tr0;
      this.lastSlabKey = slabKey;
      this.last25DKey = null;
      this.accumCount = 0;
    }

    // 2. Build/cache 5th-order Hamilton-Seidel Ray-Field LUT
    const lut = this.lensLib.getOrBuildLUT(
      state.lensId,
      focusMm,
      state.focalMm,
      state.fNumber,
      tier.S,
      tier.KRot,
      state.irisBlades,
      0.0,
      64
    );
    this._uploadLut(lut);

    // 3. Determine if we need a new optical render / progressive refinement pass
    const lensKey = [
      slabKey, lut.key, state.lensId, state.irisBlades,
    ].join("|");

    if (lensKey !== this.lastLensPassKey) {
      this.lastLensPassKey = lensKey;
      this.accumCount = 0;
    }

    const targetSpp = state.autoRefine ? tier.targetSpp : tier.S;
    const currentSpp = this.accumCount * tier.S;
    const needLens = currentSpp < targetSpp;
    let lensMs = this.lastStats.lensMs;

    if (needLens) {
      const tl0 = performance.now();
      const rotId = this.accumCount % tier.KRot;
      const bankOff = rotId * tier.S;
      for (let i = 0; i < tier.S; i++) {
        this._uvBankScratch[i * 2 + 0] = lut.uvAll[(bankOff + i) * 2 + 0];
        this._uvBankScratch[i * 2 + 1] = lut.uvAll[(bankOff + i) * 2 + 1];
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.lensCurrFbo);
      gl.viewport(0, 0, W, H);
      gl.useProgram(this.progPolyLens);
      gl.bindVertexArray(this.quadVao);

      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.slabTexArray); gl.uniform1i(this.uLens.uSlabArray, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.lutTex.r); gl.uniform1i(this.uLens.uLutR, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.lutTex.g); gl.uniform1i(this.uLens.uLutG, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.lutTex.b); gl.uniform1i(this.uLens.uLutB, 3);
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, this.lutTex.det); gl.uniform1i(this.uLens.uLutDet, 4);

      gl.uniform1i(this.uLens.uWidth, W);
      gl.uniform1i(this.uLens.uHeight, H);
      gl.uniform1i(this.uLens.uPadW, this.padW);
      gl.uniform1i(this.uLens.uPadH, this.padH);
      gl.uniform1i(this.uLens.uNumSlabs, tier.L);
      gl.uniform1i(this.uLens.uNr, lut.Nr);
      gl.uniform1i(this.uLens.uS, tier.S);
      gl.uniform1i(this.uLens.uBankOff, bankOff);
      gl.uniform1i(this.uLens.uMaxMip, this.maxMip);
      gl.uniform1i(this.uLens.uHasChroma, lut.hasChroma ? 1 : 0);
      gl.uniform1i(this.uLens.uIrisBlades, state.irisBlades);

      gl.uniform1f(this.uLens.uFocalPx, fRefPx);
      gl.uniform2f(this.uLens.uPadPrincipal, 0.5 * W + this.pad, 0.5 * H + this.pad);
      gl.uniform1f(this.uLens.uSensorWmm, 36.0);
      gl.uniform1f(this.uLens.uRMaxMm, lut.rMaxMm);
      gl.uniform1f(this.uLens.uInvZfMm, lut.invZfMm);
      gl.uniform1f(this.uLens.uStopScale, lut.stopScale);
      gl.uniform1f(this.uLens.uInvSqueeze, 1.0 / Math.max(lut.anamorphicSqueeze, 1.0));
      gl.uniform1f(this.uLens.uAnamorphicFlare, lut.anamorphicFlare);
      gl.uniform1f(this.uLens.uBubbleBoost, lut.bubbleRingBoost);
      gl.uniform1f(this.uLens.uCenterSurv, lut.centerSurv);
      gl.uniform1f(this.uLens.uVignetteStrength, 0.28);

      gl.uniform1fv(this.uLens.uSlabInvZmm, this.sorter.slabInvZmm.subarray(0, 16));
      gl.uniform2fv(this.uLens.uUvBank, this._uvBankScratch);
      gl.uniform1fv(this.uLens.uBarrel, lut.barrel);

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // Progressive accumulation ping-pong
      const nextCount = this.accumCount + 1;
      const writeIdx = 1 - this.accumRead;
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.accumFbos[writeIdx]);
      gl.useProgram(this.progAccum);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.accumTexs[this.accumRead]); gl.uniform1i(this.uAccum.uPrev, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.lensCurrTex); gl.uniform1i(this.uAccum.uCurr, 1);
      gl.uniform1f(this.uAccum.uWeight, 1.0 / nextCount);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      this.accumRead = writeIdx;
      this.accumCount = nextCount;
      lensMs = performance.now() - tl0;
    }

    // 4. Optional 2.5D Depth-Blur pass (only when split compare uses 2.5D!)
    const uses25D = state.splitEnabled ? (state.leftMode === 1 || state.rightMode === 1) : (state.rightMode === 1);
    const key25D = `${slabKey}|${state.focalMm.toFixed(2)}|${state.fNumber.toFixed(3)}|${state.focusDepth.toFixed(4)}`;
    if (uses25D && key25D !== this.last25DKey) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.depth25DFbo);
      gl.viewport(0, 0, W, H);
      gl.useProgram(this.prog25D);
      gl.bindVertexArray(this.quadVao);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.pinholeRgbTex); gl.uniform1i(this.u25D.uPinholeRgb, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.pinholeDepthTex); gl.uniform1i(this.u25D.uPinholeDepth, 1);
      gl.uniform2f(this.u25D.uResolution, W, H);
      gl.uniform1f(this.u25D.uFocalPx, fRefPx);
      gl.uniform1f(this.u25D.uFocalMm, state.focalMm);
      gl.uniform1f(this.u25D.uFNumber, state.fNumber);
      gl.uniform1f(this.u25D.uFocusDepth, state.focusDepth);
      gl.uniform1f(this.u25D.uSceneToMm, this.scene.sceneToMm);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      this.last25DKey = key25D;
    }

    // 5. Final Display & Split-Curtain Tone-Map pass
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    gl.useProgram(this.progDisplay);
    gl.bindVertexArray(this.quadVao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.pinholeRgbTex); gl.uniform1i(this.uDisp.uPinhole, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.depth25DTex); gl.uniform1i(this.uDisp.uDepth25D, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.accumTexs[this.accumRead]); gl.uniform1i(this.uDisp.uOpenLens, 2);
    gl.uniform1i(this.uDisp.uSplitEnabled, state.splitEnabled ? 1 : 0);
    gl.uniform1i(this.uDisp.uLeftMode, state.leftMode);
    gl.uniform1i(this.uDisp.uRightMode, state.rightMode);
    gl.uniform1f(this.uDisp.uSplitPos, state.splitPos);
    gl.uniform1i(this.uDisp.uTonemapMode, state.tonemap === "aces" ? 1 : state.tonemap === "reinhard" ? 2 : 0);
    gl.uniform1i(this.uDisp.uIsLinearHdr, this.scene.isLinearHdr ? 1 : 0);
    gl.uniform1f(this.uDisp.uExposure, Math.pow(2.0, state.exposureEv));
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);

    const frameMs = performance.now() - tFrame0;
    this.lastStats = {
      frameMs,
      sortMs,
      slabMs,
      lensMs,
      currentSpp: Math.min(targetSpp, this.accumCount * tier.S),
      targetSpp,
      numSlabs: tier.L,
      nVis,
    };

    return this.accumCount * tier.S < targetSpp; // true if more progressive passes remain
  }
}
