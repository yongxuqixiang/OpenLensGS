// GLSL ES 3.00 shaders for pure-browser WebGL2 OpenLensGS (FastPolyLens-v3 port).

export const QUAD_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

// Shared instanced 3DGS EWA covariance projection vertex shader.
// OpenCV camera convention: +x right, +y down, +z forward.
// Outputs top-down pixel coordinates mapped to WebGL NDC (ndc_y = 1 - 2 * py / H).
export const SPLAT_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 aQuad;
layout(location = 1) in int aSplatIdx;

uniform sampler2D uTex0; // (x, y, z, opacity)
uniform sampler2D uTex1; // (c00, c01, c02, c11)
uniform sampler2D uTex2; // (c12, c22, 0, 0)
uniform sampler2D uTex3; // (r, g, b, 1)

uniform int uTexWidth;
uniform mat4 uViewMat;   // row-major passed transposed (standard GL column-major upload)
uniform vec2 uViewport;  // (Wp, Hp)
uniform vec2 uPrincipal; // (cx_pad, cy_pad)
uniform float uFocalPx;
uniform float uScaleMult;

out vec3 vColor;
out float vOpacity;
out float vDepth;
out vec2 vMahal;

void main() {
  int tx = aSplatIdx % uTexWidth;
  int ty = aSplatIdx / uTexWidth;
  ivec2 tc = ivec2(tx, ty);

  vec4 t0 = texelFetch(uTex0, tc, 0);
  vec4 t1 = texelFetch(uTex1, tc, 0);
  vec4 t2 = texelFetch(uTex2, tc, 0);
  vec4 t3 = texelFetch(uTex3, tc, 0);

  vec3 pos = t0.xyz;
  float opacity = t0.w;
  if (opacity < 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec3 pCam = (uViewMat * vec4(pos, 1.0)).xyz;
  float z = pCam.z;
  if (z <= 0.05) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float invZ = 1.0 / z;
  float invZ2 = invZ * invZ;
  float cx = uPrincipal.x + uFocalPx * (pCam.x * invZ);
  float cy = uPrincipal.y + uFocalPx * (pCam.y * invZ);

  // Symmetric 3D covariance in world space
  mat3 Sigma = mat3(
    t1.x, t1.y, t1.z,
    t1.y, t1.w, t2.x,
    t1.z, t2.x, t2.y
  );

  mat3 W = mat3(uViewMat); // world->cam rotation
  // Exact gsplat EWA Jacobian clamp
  float limX = 1.3 * (0.5 * uViewport.x / max(uFocalPx, 1.0));
  float limY = 1.3 * (0.5 * uViewport.y / max(uFocalPx, 1.0));
  float txCl = clamp(pCam.x * invZ, -limX, limX);
  float tyCl = clamp(pCam.y * invZ, -limY, limY);
  float fxInvZ = uFocalPx * invZ;
  float j02 = -uFocalPx * txCl * invZ;
  float j12 = -uFocalPx * tyCl * invZ;

  // T = W * J^T (in column-major mat3: columns are J rows mapped back? Compute explicitly!)
  mat3 J = mat3(
    fxInvZ, 0.0,    0.0,
    0.0,    fxInvZ, 0.0,
    j02,    j12,    0.0
  ); // note: J is 2x3 padded with row 2 = 0 in GLSL column-major

  mat3 M = J * W;
  mat3 cov3 = M * Sigma * transpose(M);

  float a = cov3[0][0] + 0.25;
  float b = cov3[0][1];
  float d = cov3[1][1] + 0.25;

  float det = a * d - b * b;
  if (det <= 1e-6) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float mid = 0.5 * (a + d);
  float disc = sqrt(max(0.01, (0.5 * (a - d)) * (0.5 * (a - d)) + b * b));
  float lam1 = max(0.1, mid + disc);
  float lam2 = max(0.1, mid - disc);

  vec2 v1;
  if (abs(b) > 1e-5) {
    v1 = normalize(vec2(lam1 - d, b));
  } else {
    v1 = (a >= d) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
  }
  vec2 v2 = vec2(-v1.y, v1.x);

  vec2 rawR = 3.0 * sqrt(vec2(lam1, lam2));
  float maxR = max(uViewport.x, uViewport.y) * 1.5;
  vec2 clampR = min(rawR, vec2(maxR)) * uScaleMult;

  float boundR = max(clampR.x, clampR.y);
  if (cx + boundR < 0.0 || cx - boundR > uViewport.x || cy + boundR < 0.0 || cy - boundR > uViewport.y) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec2 offset = aQuad.x * clampR.x * v1 + aQuad.y * clampR.y * v2;
  vec2 pPx = vec2(cx, cy) + offset;

  float ndcX = 2.0 * (pPx.x / uViewport.x) - 1.0;
  float ndcY = 1.0 - 2.0 * (pPx.y / uViewport.y);

  gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);
  vColor = t3.rgb;
  vOpacity = opacity;
  vDepth = z;
  // Scale Mahalanobis coordinates proportionally when clamped so large splats never shrink/distort
  vMahal = aQuad * 3.0 * (clampR / max(rawR, vec2(1e-4)));
}
`;

export const SPLAT_FS = `#version 300 es
precision highp float;

in vec3 vColor;
in float vOpacity;
in float vDepth;
in vec2 vMahal;

out vec4 fragColor;

void main() {
  float r2 = dot(vMahal, vMahal);
  if (r2 > 9.0) discard;
  float alpha = vOpacity * exp(-0.5 * r2);
  if (alpha < 0.004) discard;
  alpha = min(alpha, 0.99);
  fragColor = vec4(vColor * alpha, alpha);
}
`;

// MRT Pinhole + Expected Depth shader (for Click-to-Focus depth probe & 2.5D split baseline)
export const PINHOLE_DEPTH_FS = `#version 300 es
precision highp float;

in vec3 vColor;
in float vOpacity;
in float vDepth;
in vec2 vMahal;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDepth;

void main() {
  float r2 = dot(vMahal, vMahal);
  if (r2 > 9.0) discard;
  float alpha = vOpacity * exp(-0.5 * r2);
  if (alpha < 0.004) discard;
  alpha = min(alpha, 0.99);
  outColor = vec4(vColor * alpha, alpha);
  outDepth = vec4(vDepth * alpha, alpha, 0.0, alpha);
}
`;

// FastPolyLens-v3 Multi-Aperture Slab Integrator (Fragment Shader)
export const POLYLENS_FS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;

uniform sampler2DArray uSlabArray;
uniform sampler2D uLutR;
uniform sampler2D uLutG;
uniform sampler2D uLutB;
uniform sampler2D uLutDet;

uniform int uWidth;
uniform int uHeight;
uniform int uPadW;
uniform int uPadH;
uniform int uNumSlabs;
uniform int uNr;
uniform int uS;
uniform int uBankOff;
uniform int uMaxMip;
uniform int uHasChroma;
uniform int uIrisBlades;

uniform float uFocalPx;
uniform vec2 uPadPrincipal; // (0.5*W + pad, 0.5*H + pad)
uniform float uSensorWmm;
uniform float uRMaxMm;
uniform float uInvZfMm;
uniform float uStopScale;
uniform float uInvSqueeze;
uniform float uAnamorphicFlare;
uniform float uBubbleBoost;
uniform float uCenterSurv;
uniform float uVignetteStrength;

uniform float uSlabInvZmm[16];
uniform vec2 uUvBank[64];
uniform float uBarrel[15]; // 3 x 5

out vec4 fragColor;

void main() {
  float px = gl_FragCoord.x;
  float py = float(uHeight) - gl_FragCoord.y; // top-down OpenCV pixel coord

  float sensorHmm = uSensorWmm * (float(uHeight) / float(uWidth));
  float xsMm = (px / float(uWidth) - 0.5) * uSensorWmm;
  float ysMm = (py / float(uHeight) - 0.5) * sensorHmm;
  float rhoMm = length(vec2(xsMm, ysMm));
  float cosP = (rhoMm > 1e-6) ? (xsMm / rhoMm) : 1.0;
  float sinP = (rhoMm > 1e-6) ? (ysMm / rhoMm) : 0.0;
  float rho = min(rhoMm / uRMaxMm, 1.0);
  float rho2 = rho * rho;
  float rho3 = rho2 * rho;

  float rf = rho * float(uNr - 1);
  int r0 = clamp(int(floor(rf)), 0, uNr - 1);
  int r1 = min(uNr - 1, r0 + 1);
  float rFrac = rf - float(r0);

  // Precompute 3-stop mechanical elliptical cat's-eye barrel
  float bRk2[3];
  float bCk[3];
  float bEk[3];
  for (int k = 0; k < 3; k++) {
    int bo = k * 5;
    float rk = max(abs(uBarrel[bo + 0]) + uBarrel[bo + 1] * rho2, 0.05);
    bRk2[k] = rk * rk;
    bCk[k] = (k == 0) ? 0.0 : (uBarrel[bo + 2] * rho + uBarrel[bo + 3] * rho3);
    bEk[k] = clamp(1.0 + uBarrel[bo + 4] * rho2, 0.3, 3.0);
  }

  float nbF = float(uIrisBlades);
  float polySec = (uIrisBlades >= 5) ? (6.283185307 / nbF) : 1.0;
  float polyApoth = (uIrisBlades >= 5) ? (uStopScale * cos(3.14159265 / nbF)) : 1.0;

  float fCellU = uFocalPx * 0.38 * max(abs(uBarrel[0]) * uStopScale, 0.15) * inversesqrt(float(max(uS, 1)));
  float invWp = 1.0 / float(uPadW);
  float invHp = 1.0 / float(uPadH);

  vec3 acc = vec3(0.0);
  float wSurv = 0.0;

  for (int s = 0; s < 64; s++) {
    if (s >= uS) break;
    vec2 uv = uUvBank[s];
    float uPar = uv.x;
    float uPerp = uv.y;
    float up2 = uPerp * uPerp;

    // 3-stop cat's-eye barrel clip
    bool ok = true;
    for (int k = 0; k < 3; k++) {
      float du = uPar - bCk[k];
      if (bEk[k] * du * du + up2 > bRk2[k]) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;

    // Screen-aligned N-blade polygonal iris clip
    if (uIrisBlades >= 5) {
      float ug = uPar * cosP - uPerp * sinP;
      float vg = uPar * sinP + uPerp * cosP;
      float ang = atan(vg, ug);
      float am = mod(ang + 6.283185307 + 0.5 * polySec, polySec) - 0.5 * polySec;
      float rp = polyApoth / max(cos(am), 0.1);
      if (uPar * uPar + up2 > rp * rp) continue;
    }

    // Subtle Trioplan outer caustic soap-bubble rim weighting when enabled
    float sw = 1.0;
    if (uBubbleBoost > 0.01) {
      float rPup = sqrt(uPar * uPar + up2) / max(uStopScale, 0.05);
      sw = 1.0 + uBubbleBoost * 1.45 * smoothstep(0.62, 0.99, rPup);
    }
    wSurv += sw;

    int lutX = uBankOff + s;
    vec4 g0 = texelFetch(uLutG, ivec2(lutX, r0), 0);
    vec4 g1 = texelFetch(uLutG, ivec2(lutX, r1), 0);
    vec4 g = mix(g0, g1, rFrac);

    vec4 d0 = texelFetch(uLutDet, ivec2(lutX, r0), 0);
    vec4 d1 = texelFetch(uLutDet, ivec2(lutX, r1), 0);
    vec4 dt = mix(d0, d1, rFrac);

    float txRaw = g.x * cosP - g.z * sinP;
    float tyRaw = g.x * sinP + g.z * cosP;
    float oxRaw = g.y * cosP - g.w * sinP;
    float oyRaw = g.y * sinP + g.w * cosP;

    // Focus-centered anamorphic squeeze: keeps in-focus plane crisp while squeezing defocus 2:1!
    float pfX = txRaw + uInvZfMm * oxRaw;
    float oxSq = oxRaw * uInvSqueeze;
    float txEff = pfX - uInvZfMm * oxSq;

    float bxG = uPadPrincipal.x + uFocalPx * txEff;
    float byG = uPadPrincipal.y + uFocalPx * tyRaw;
    float oxG = uFocalPx * oxSq;
    float oyG = uFocalPx * oyRaw;

    vec4 chR = g, chB = g;
    float bxR = bxG, byR = byG, oxR = oxG, oyR = oyG;
    float bxB = bxG, byB = byG, oxB = oxG, oyB = oyG;
    if (uHasChroma != 0) {
      chR = mix(texelFetch(uLutR, ivec2(lutX, r0), 0), texelFetch(uLutR, ivec2(lutX, r1), 0), rFrac);
      chB = mix(texelFetch(uLutB, ivec2(lutX, r0), 0), texelFetch(uLutB, ivec2(lutX, r1), 0), rFrac);
      float txR = chR.x * cosP - chR.z * sinP;
      float tyR = chR.x * sinP + chR.z * cosP;
      float oxRr = chR.y * cosP - chR.w * sinP;
      float oyRr = chR.y * sinP + chR.w * cosP;
      float pfXR = txR + uInvZfMm * oxRr;
      float oxRSq = oxRr * uInvSqueeze;
      bxR = uPadPrincipal.x + uFocalPx * (pfXR - uInvZfMm * oxRSq);
      byR = uPadPrincipal.y + uFocalPx * tyR;
      oxR = uFocalPx * oxRSq;
      oyR = uFocalPx * oyRr;

      float txB = chB.x * cosP - chB.z * sinP;
      float tyB = chB.x * sinP + chB.z * cosP;
      float oxBr = chB.y * cosP - chB.w * sinP;
      float oyBr = chB.y * sinP + chB.w * cosP;
      float pfXB = txB + uInvZfMm * oxBr;
      float oxBSq = oxBr * uInvSqueeze;
      bxB = uPadPrincipal.x + uFocalPx * (pfXB - uInvZfMm * oxBSq);
      byB = uPadPrincipal.y + uFocalPx * tyB;
      oxB = uFocalPx * oxBSq;
      oyB = uFocalPx * oyBr;
    }

    vec3 T = vec3(1.0);
    vec3 col = vec3(0.0);

    for (int l = 0; l < 16; l++) {
      if (l >= uNumSlabs) break;
      if (T.r < 1e-3 && T.g < 1e-3 && T.b < 1e-3) break;

      float iz = uSlabInvZmm[l];
      float det = iz * (iz * dt.z + dt.y) + dt.x;
      float rIso = sqrt(abs(det)) * fCellU;
      float mipLvl = (rIso < 1.35) ? 0.0 : clamp(log2(rIso), 0.0, float(uMaxMip));

      vec2 uvG = vec2((bxG + iz * oxG) * invWp, 1.0 - (byG + iz * oyG) * invHp);
      if (uHasChroma == 0) {
        vec4 val = textureLod(uSlabArray, vec3(uvG, float(l)), mipLvl);
        col += T * val.rgb;
        T *= clamp(1.0 - val.a, 0.0, 1.0);
      } else {
        vec2 uvR = vec2((bxR + iz * oxR) * invWp, 1.0 - (byR + iz * oyR) * invHp);
        vec2 uvB = vec2((bxB + iz * oxB) * invWp, 1.0 - (byB + iz * oyB) * invHp);
        vec4 vR = textureLod(uSlabArray, vec3(uvR, float(l)), mipLvl);
        vec4 vG = textureLod(uSlabArray, vec3(uvG, float(l)), mipLvl);
        vec4 vB = textureLod(uSlabArray, vec3(uvB, float(l)), mipLvl);
        col.r += T.r * vR.r;
        col.g += T.g * vG.g;
        col.b += T.b * vB.b;
        T.r *= clamp(1.0 - vR.a, 0.0, 1.0);
        T.g *= clamp(1.0 - vG.a, 0.0, 1.0);
        T.b *= clamp(1.0 - vB.a, 0.0, 1.0);
      }
    }

    acc += sw * col;
  }

  vec3 outRgb = (wSurv > 0.1) ? (acc / wSurv) : vec3(0.0);

  // Smooth continuous physical vignetting (avoids discrete ray-count bullseye rings)
  if (uVignetteStrength > 0.0) {
    float vig = 1.0 - uVignetteStrength * (rho2 * (0.55 + 0.45 * rho2));
    outRgb *= clamp(vig, 0.25, 1.0);
  }

  // Subtle Cooke 2x anamorphic horizontal cyan streak on bright HDR highlights
  if (uAnamorphicFlare > 0.01) {
    vec3 streak = vec3(0.0);
    float midSlabs = float(max(0, uNumSlabs - 1));
    float cxU = (px + uPadPrincipal.x - 0.5 * float(uWidth)) * invWp;
    float cyV = 1.0 - (py + uPadPrincipal.y - 0.5 * float(uHeight)) * invHp;
    for (int l = 0; l < 16; l++) {
      if (l >= uNumSlabs) break;
      float fl = float(l);
      for (int k = -3; k <= 3; k++) {
        if (k == 0) continue;
        float off = float(k) * 0.022;
        vec3 s = textureLod(uSlabArray, vec3(clamp(cxU + off, 0.0, 1.0), cyV, fl), 2.0).rgb;
        float lum = dot(s, vec3(0.299, 0.587, 0.114));
        float hi = max(0.0, lum - 1.15);
        float w = exp(-float(k * k) * 0.22);
        streak += vec3(0.22, 0.68, 1.0) * (hi * w);
      }
    }
    outRgb += streak * (uAnamorphicFlare * 0.08 / max(1.0, midSlabs * 0.4));
  }

  fragColor = vec4(outRgb, 1.0);
}
`;

// Temporal progressive accumulation shader (mixes prev + current sub-frame with exact 1/N weight)
export const ACCUM_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uCurr;
uniform float uWeight; // 1.0 / accumCount
out vec4 fragColor;
void main() {
  vec3 c = texture(uCurr, vUv).rgb;
  if (uWeight >= 0.999) {
    fragColor = vec4(c, 1.0);
    return;
  }
  vec3 p = texture(uPrev, vUv).rgb;
  fragColor = vec4(mix(p, c, uWeight), 1.0);
}
`;

// Fair single-layer 2.5D depth-blur baseline (48-tap Vogel disk, same focal/f-number/focus)
// Deliberately exposes single-depth-buffer foreground occlusion halo artifacts vs. True 3D!
export const DEPTH25D_FS = `#version 300 es
precision highp float;
in vec2 vUv;

uniform sampler2D uPinholeRgb;
uniform sampler2D uPinholeDepth;
uniform vec2 uResolution;
uniform float uFocalPx;
uniform float uFocalMm;
uniform float uFNumber;
uniform float uFocusDepth;
uniform float uSceneToMm;

out vec4 fragColor;

float computeCoc(float z) {
  float AMm = uFocalMm / (2.0 * max(uFNumber, 0.5));
  float cocScale = uFocalPx * (AMm / max(uSceneToMm, 1e-3));
  float coc = abs(cocScale * (1.0 / max(uFocusDepth, 0.05) - 1.0 / max(z, 0.05)));
  return clamp(coc, 0.0, 56.0);
}

void main() {
  vec2 invRes = 1.0 / uResolution;
  vec4 d0 = texture(uPinholeDepth, vUv);
  float z0 = (d0.y > 0.03) ? (d0.x / d0.y) : 100.0;
  float r0 = computeCoc(z0);
  if (r0 < 0.7) {
    fragColor = vec4(texture(uPinholeRgb, vUv).rgb, 1.0);
    return;
  }

  vec3 acc = texture(uPinholeRgb, vUv).rgb;
  float wSum = 1.0;
  const float GOLDEN = 2.399963229728653;
  const int TAPS = 40;

  for (int i = 0; i < TAPS; i++) {
    float fi = float(i) + 0.5;
    float rN = sqrt(fi / float(TAPS));
    float ang = fi * GOLDEN;
    vec2 dir = vec2(cos(ang), sin(ang));
    vec2 uvS = clamp(vUv + dir * (rN * r0) * invRes, 0.0, 1.0);
    vec4 ds = texture(uPinholeDepth, uvS);
    float zs = (ds.y > 0.03) ? (ds.x / ds.y) : 100.0;
    float rs = computeCoc(zs);

    // Classic single-layer gather weight (cannot see occluded background behind foreground!)
    float w = smoothstep(rN * r0 - 1.5, rN * r0 + 1.5, max(rs, r0 * 0.65));
    if (zs < z0 - 0.12 && rs < r0 * 0.5) w *= 0.25;
    acc += texture(uPinholeRgb, uvS).rgb * w;
    wSum += w;
  }

  fragColor = vec4(acc / max(wSum, 1e-4), 1.0);
}
`;

// Final display & split-curtain composite + ACES/Reinhard/Linear tone-mapping shader
export const DISPLAY_FS = `#version 300 es
precision highp float;
in vec2 vUv;

uniform sampler2D uPinhole;
uniform sampler2D uDepth25D;
uniform sampler2D uOpenLens;

uniform int uSplitEnabled;
uniform int uLeftMode;   // 0=pinhole, 1=2.5d, 2=openlens
uniform int uRightMode;
uniform float uSplitPos;
uniform int uTonemapMode; // 0=linear, 1=aces, 2=reinhard
uniform int uIsLinearHdr;
uniform float uExposure;

out vec4 fragColor;

vec3 sampleMode(int mode, vec2 uv) {
  if (mode == 0) return texture(uPinhole, uv).rgb;
  if (mode == 1) return texture(uDepth25D, uv).rgb;
  return texture(uOpenLens, uv).rgb;
}

vec3 toneMap(vec3 col) {
  vec3 c = max(col * uExposure, vec3(0.0));
  if (uIsLinearHdr == 0) {
    return clamp(c, 0.0, 1.0);
  }
  if (uTonemapMode == 1) {
    // ACES filmic
    vec3 m = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
    return pow(max(m, vec3(1e-7)), vec3(1.0 / 2.2));
  }
  if (uTonemapMode == 2) {
    // Reinhard
    vec3 m = c / (1.0 + c);
    return pow(max(m, vec3(1e-7)), vec3(1.0 / 2.2));
  }
  return clamp(pow(max(c, vec3(1e-7)), vec3(1.0 / 2.2)), 0.0, 1.0);
}

void main() {
  vec3 col;
  if (uSplitEnabled != 0) {
    col = (vUv.x < uSplitPos) ? sampleMode(uLeftMode, vUv) : sampleMode(uRightMode, vUv);
  } else {
    col = sampleMode(uRightMode, vUv);
  }
  fragColor = vec4(toneMap(col), 1.0);
}
`;
