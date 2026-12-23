// Decoupled FastPolyLens-v3 WebGL2 optical post-pass operating cleanly on PlayCanvas's GL context.
// Saves and restores all mutated GL bindings so PlayCanvas's GraphicsDevice cache stays 100% consistent.

import { ACCUM_FS, DEPTH25D_FS, DISPLAY_FS, POLYLENS_FS, QUAD_VS } from "./shaders.js";

export const TIERS = {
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

function saveGlState(gl) {
  const units = [];
  for (let i = 0; i < 5; i++) {
    gl.activeTexture(gl.TEXTURE0 + i);
    units.push({
      t2d: gl.getParameter(gl.TEXTURE_BINDING_2D),
      tArr: gl.getParameter(gl.TEXTURE_BINDING_2D_ARRAY),
    });
  }
  return {
    activeTex: gl.getParameter(gl.ACTIVE_TEXTURE),
    units,
    program: gl.getParameter(gl.CURRENT_PROGRAM),
    vao: gl.getParameter(gl.VERTEX_ARRAY_BINDING),
    arrayBuf: gl.getParameter(gl.ARRAY_BUFFER_BINDING),
    fbo: gl.getParameter(gl.FRAMEBUFFER_BINDING),
    viewport: gl.getParameter(gl.VIEWPORT),
    blend: gl.isEnabled(gl.BLEND),
    depthTest: gl.isEnabled(gl.DEPTH_TEST),
    cullFace: gl.isEnabled(gl.CULL_FACE),
    scissorTest: gl.isEnabled(gl.SCISSOR_TEST),
    colorMask: gl.getParameter(gl.COLOR_WRITEMASK),
  };
}

function restoreGlState(gl, st, clearUnits = false) {
  gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo);
  gl.viewport(st.viewport[0], st.viewport[1], st.viewport[2], st.viewport[3]);
  gl.useProgram(st.program);
  gl.bindVertexArray(st.vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, st.arrayBuf);
  if (st.blend) gl.enable(gl.BLEND); else gl.disable(gl.BLEND);
  if (st.depthTest) gl.enable(gl.DEPTH_TEST); else gl.disable(gl.DEPTH_TEST);
  if (st.cullFace) gl.enable(gl.CULL_FACE); else gl.disable(gl.CULL_FACE);
  if (st.scissorTest) gl.enable(gl.SCISSOR_TEST); else gl.disable(gl.SCISSOR_TEST);
  gl.colorMask(st.colorMask[0], st.colorMask[1], st.colorMask[2], st.colorMask[3]);
  for (let i = 0; i < st.units.length; i++) {
    gl.activeTexture(gl.TEXTURE0 + i);
    if (clearUnits) {
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    } else {
      gl.bindTexture(gl.TEXTURE_2D, st.units[i].t2d);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, st.units[i].tArr);
    }
  }
  gl.activeTexture(st.activeTex);
}

export class OpenLensOpticalPass {
  constructor(gl, lensLib) {
    this.gl = gl;
    this.lensLib = lensLib;

    const extColorFloat = gl.getExtension("EXT_color_buffer_float");
    const extColorHalf = gl.getExtension("EXT_color_buffer_half_float");
    gl.getExtension("EXT_float_blend");
    gl.getExtension("OES_texture_float_linear");

    this.hasFloatFbo = Boolean(extColorFloat);
    this.hasHalfFbo = Boolean(extColorFloat || extColorHalf);

    if (this.hasHalfFbo) {
      this.slabInternalFmt = gl.RGBA16F;
      this.slabType = gl.HALF_FLOAT;
      this.colorInternalFmt = gl.RGBA16F;
      this.colorType = gl.HALF_FLOAT;
    } else {
      this.slabInternalFmt = gl.RGBA8;
      this.slabType = gl.UNSIGNED_BYTE;
      this.colorInternalFmt = gl.RGBA8;
      this.colorType = gl.UNSIGNED_BYTE;
    }

    const st = saveGlState(gl);
    try {
      this.progPolyLens = linkProgram(gl, QUAD_VS, POLYLENS_FS, "PolyLens");
      this.progAccum = linkProgram(gl, QUAD_VS, ACCUM_FS, "Accum");
      this.prog25D = linkProgram(gl, QUAD_VS, DEPTH25D_FS, "Depth25D");
      this.progDisplay = linkProgram(gl, QUAD_VS, DISPLAY_FS, "Display");

      const quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
      this.quadVbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
      gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);

      this.quadVao = gl.createVertexArray();
      gl.bindVertexArray(this.quadVao);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);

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
    } finally {
      restoreGlState(gl, st);
    }

    this.fboW = 0;
    this.fboH = 0;
    this.pad = 0;
    this.padW = 0;
    this.padH = 0;
    this.numSlabs = 0;
    this.maxMip = 0;

    this.slabTexArray = null;
    this.lutTex = null;
    this.currentLutKey = null;
    this.lensCurrTex = null;
    this.lensCurrFbo = null;
    this.depth25DTex = null;
    this.depth25DFbo = null;
    this.accumTexs = null;
    this.accumFbos = null;

    this.accumCount = 0;
    this.accumRead = 0;
    this.lastLensPassKey = null;
    this.last25DKey = null;
    this._uvBankScratch = new Float32Array(128);
  }

  _locs(prog, names) {
    const out = {};
    for (const n of names) out[n] = this.gl.getUniformLocation(prog, n);
    return out;
  }

  _destroyTargets() {
    const gl = this.gl;
    if (this.slabTexArray) gl.deleteTexture(this.slabTexArray);
    if (this.lensCurrFbo) gl.deleteFramebuffer(this.lensCurrFbo);
    if (this.lensCurrTex) gl.deleteTexture(this.lensCurrTex);
    if (this.depth25DFbo) gl.deleteFramebuffer(this.depth25DFbo);
    if (this.depth25DTex) gl.deleteTexture(this.depth25DTex);
    if (this.accumFbos) {
      this.accumFbos.forEach((f) => gl.deleteFramebuffer(f));
      this.accumTexs.forEach((t) => gl.deleteTexture(t));
    }
    this.slabTexArray = null;
    this.lensCurrFbo = null;
    this.depth25DFbo = null;
    this.accumFbos = null;
  }

  ensureTargets(W, H, tierName) {
    const tier = TIERS[tierName] || TIERS.balanced;
    const rawPad = Math.min(Math.max(W, H) * tier.guardRatio, tier.maxGuard);
    const pad = Math.ceil(rawPad / 16) * 16;
    const L = tier.L;

    if (this.fboW === W && this.fboH === H && this.pad === pad && this.numSlabs === L) {
      return tier;
    }

    const gl = this.gl;
    const st = saveGlState(gl);
    try {
      this._destroyTargets();
      this.fboW = W;
      this.fboH = H;
      this.pad = pad;
      this.padW = W + 2 * pad;
      this.padH = H + 2 * pad;
      this.numSlabs = L;
      this.maxMip = Math.min(4, Math.floor(Math.log2(Math.min(this.padW, this.padH))));

      const levels = this.maxMip + 1;
      const slabTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, slabTex);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, levels, this.slabInternalFmt, this.padW, this.padH, L);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      this.slabTexArray = slabTex;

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
    } finally {
      restoreGlState(gl, st, true);
    }

    this.accumCount = 0;
    this.lastLensPassKey = null;
    this.last25DKey = null;
    return tier;
  }

  copySlabLayer(srcFbo, layerIdx) {
    const gl = this.gl;
    const st = saveGlState(gl);
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, srcFbo);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.slabTexArray);
      gl.copyTexSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, layerIdx, 0, 0, this.padW, this.padH);
    } finally {
      restoreGlState(gl, st, true);
    }
  }

  generateSlabMipmaps() {
    const gl = this.gl;
    const st = saveGlState(gl);
    try {
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.slabTexArray);
      gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    } finally {
      restoreGlState(gl, st, true);
    }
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

  resetAccum() {
    this.accumCount = 0;
    this.lastLensPassKey = null;
    this.last25DKey = null;
  }

  run(state, tier, slabKey, slabInvZmm, sceneMeta, pinholeRgbGlTex, pinholeDepthGlTex, forceResetAccum = false) {
    const gl = this.gl;
    const W = this.fboW;
    const H = this.fboH;
    const fRefPx = W * (state.focalMm / 36.0);
    const focusMm = Math.max(state.focusDepth * sceneMeta.sceneToMm, 50.0);

    const lut = this.lensLib.getOrBuildLUT(
      state.lensId, focusMm, state.focalMm, state.fNumber,
      tier.S, tier.KRot, state.irisBlades, 0.0, 64
    );

    const lensKey = `${slabKey}|${lut.key}|${state.lensId}|${state.irisBlades}`;
    if (forceResetAccum || lensKey !== this.lastLensPassKey) {
      this.lastLensPassKey = lensKey;
      this.accumCount = 0;
    }

    const targetSpp = state.autoRefine ? tier.targetSpp : tier.S;
    const currentSpp = this.accumCount * tier.S;
    const needLens = currentSpp < targetSpp;
    let lensMs = 0;

    const st = saveGlState(gl);
    try {
      this._uploadLut(lut);
      gl.disable(gl.BLEND);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.SCISSOR_TEST);
      gl.colorMask(true, true, true, true);
      gl.bindVertexArray(this.quadVao);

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

        gl.uniform1fv(this.uLens.uSlabInvZmm, slabInvZmm.subarray(0, 16));
        gl.uniform2fv(this.uLens.uUvBank, this._uvBankScratch);
        gl.uniform1fv(this.uLens.uBarrel, lut.barrel);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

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

      // Optional 2.5D depth-blur baseline
      const uses25D = state.splitEnabled ? (state.leftMode === 1 || state.rightMode === 1) : (state.rightMode === 1);
      const key25D = `${slabKey}|${state.focalMm.toFixed(2)}|${state.fNumber.toFixed(3)}|${state.focusDepth.toFixed(4)}`;
      if (uses25D && (forceResetAccum || key25D !== this.last25DKey)) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.depth25DFbo);
        gl.viewport(0, 0, W, H);
        gl.useProgram(this.prog25D);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, pinholeRgbGlTex); gl.uniform1i(this.u25D.uPinholeRgb, 0);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, pinholeDepthGlTex); gl.uniform1i(this.u25D.uPinholeDepth, 1);
        gl.uniform2f(this.u25D.uResolution, W, H);
        gl.uniform1f(this.u25D.uFocalPx, fRefPx);
        gl.uniform1f(this.u25D.uFocalMm, state.focalMm);
        gl.uniform1f(this.u25D.uFNumber, state.fNumber);
        gl.uniform1f(this.u25D.uFocusDepth, state.focusDepth);
        gl.uniform1f(this.u25D.uSceneToMm, sceneMeta.sceneToMm);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        this.last25DKey = key25D;
      }

      // Final Display & Split-Curtain composite directly to canvas default framebuffer
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, W, H);
      gl.useProgram(this.progDisplay);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, pinholeRgbGlTex); gl.uniform1i(this.uDisp.uPinhole, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.depth25DTex); gl.uniform1i(this.uDisp.uDepth25D, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.accumTexs[this.accumRead]); gl.uniform1i(this.uDisp.uOpenLens, 2);
      gl.uniform1i(this.uDisp.uSplitEnabled, state.splitEnabled ? 1 : 0);
      gl.uniform1i(this.uDisp.uLeftMode, state.leftMode);
      gl.uniform1i(this.uDisp.uRightMode, state.rightMode);
      gl.uniform1f(this.uDisp.uSplitPos, state.splitPos);
      gl.uniform1i(this.uDisp.uTonemapMode, state.tonemap === "aces" ? 1 : state.tonemap === "reinhard" ? 2 : 0);
      gl.uniform1i(this.uDisp.uIsLinearHdr, sceneMeta.isLinearHdr ? 1 : 0);
      gl.uniform1f(this.uDisp.uExposure, Math.pow(2.0, state.exposureEv));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } finally {
      restoreGlState(gl, st, true);
    }

    return {
      lensMs,
      currentSpp: Math.min(targetSpp, this.accumCount * tier.S),
      targetSpp,
      hasMore: this.accumCount * tier.S < targetSpp,
    };
  }
}
