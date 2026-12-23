// Pure-browser 3DGS scene loaders:
//   1. Instant built-in Procedural HDR Optical Bokeh Bench (mirrors `openlens_gs/io/synthetic_demo.py`)
//   2. Standard 32-byte `.splat` binary loader
//   3. Universal `.ply` drag-and-drop parser (binary little-endian & ASCII; 3DGS SH/RGB & 2DGS fallback)
//
// Precomputes symmetric 3D covariance Sigma = R * diag(s^2) * R^T into 4 RGBA32F GPU texture buffers.

const _C0 = 0.28209479177387814;
export const TEX_WIDTH = 2048;
export const MAX_WEB_SPLATS = 480000;

export async function maybeGunzipBuffer(buffer, nameOrUrl = "") {
  const bytes = new Uint8Array(buffer);
  const hasGzipMagic = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (!hasGzipMagic && !String(nameOrUrl).toLowerCase().endsWith(".gz")) {
    return buffer;
  }
  if (typeof DecompressionStream === "undefined") {
    throw new Error("Browser does not support DecompressionStream('gzip').");
  }
  const ds = new DecompressionStream("gzip");
  const stream = new Blob([buffer]).stream().pipeThrough(ds);
  return await new Response(stream).arrayBuffer();
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng) {
  const u1 = Math.max(rng(), 1e-7);
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function normalize3(v) {
  const n = Math.hypot(v[0], v[1], v[2]) || 1.0;
  return [v[0] / n, v[1] / n, v[2] / n];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function packGpuTextures(count, xyz, scales, quats, opacities, rgb) {
  const texH = Math.max(1, Math.ceil(count / TEX_WIDTH));
  const totalTexels = TEX_WIDTH * texH;
  const tex0 = new Float32Array(totalTexels * 4); // (x, y, z, opacity)
  const tex1 = new Float32Array(totalTexels * 4); // (c00, c01, c02, c11)
  const tex2 = new Float32Array(totalTexels * 4); // (c12, c22, 0, 0)
  const tex3 = new Float32Array(totalTexels * 4); // (r, g, b, 1)

  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    const i4 = i * 4;

    tex0[i4 + 0] = xyz[i3 + 0];
    tex0[i4 + 1] = xyz[i3 + 1];
    tex0[i4 + 2] = xyz[i3 + 2];
    tex0[i4 + 3] = opacities[i];

    // Unit quaternion (w, x, y, z) -> rotation matrix R
    let qw = quats[i4 + 0];
    let qx = quats[i4 + 1];
    let qy = quats[i4 + 2];
    let qz = quats[i4 + 3];
    const qn = Math.hypot(qw, qx, qy, qz);
    if (qn > 1e-8) {
      const inv = 1.0 / qn;
      qw *= inv; qx *= inv; qy *= inv; qz *= inv;
    } else {
      qw = 1.0; qx = 0.0; qy = 0.0; qz = 0.0;
    }

    const r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    const r01 = 2.0 * (qx * qy - qw * qz);
    const r02 = 2.0 * (qx * qz + qw * qy);
    const r10 = 2.0 * (qx * qy + qw * qz);
    const r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
    const r12 = 2.0 * (qy * qz - qw * qx);
    const r20 = 2.0 * (qx * qz - qw * qy);
    const r21 = 2.0 * (qy * qz + qw * qx);
    const r22 = 1.0 - 2.0 * (qx * qx + qy * qy);

    const sx = scales[i3 + 0];
    const sy = scales[i3 + 1];
    const sz = scales[i3 + 2];

    const m00 = r00 * sx, m01 = r01 * sy, m02 = r02 * sz;
    const m10 = r10 * sx, m11 = r11 * sy, m12 = r12 * sz;
    const m20 = r20 * sx, m21 = r21 * sy, m22 = r22 * sz;

    tex1[i4 + 0] = m00 * m00 + m01 * m01 + m02 * m02; // c00
    tex1[i4 + 1] = m00 * m10 + m01 * m11 + m02 * m12; // c01
    tex1[i4 + 2] = m00 * m20 + m01 * m21 + m02 * m22; // c02
    tex1[i4 + 3] = m10 * m10 + m11 * m11 + m12 * m12; // c11

    tex2[i4 + 0] = m10 * m20 + m11 * m21 + m12 * m22; // c12
    tex2[i4 + 1] = m20 * m20 + m21 * m21 + m22 * m22; // c22

    tex3[i4 + 0] = rgb[i3 + 0];
    tex3[i4 + 1] = rgb[i3 + 1];
    tex3[i4 + 2] = rgb[i3 + 2];
    tex3[i4 + 3] = 1.0;
  }

  return { texW: TEX_WIDTH, texH, tex0, tex1, tex2, tex3 };
}

export function createProceduralBokehBench(numGaussians = 36000, seed = 42) {
  const rng = mulberry32(seed);
  const nTotal = Math.max(4096, numGaussians | 0);
  const nFg = Math.floor(nTotal * 0.16);
  const nSubj = Math.floor(nTotal * 0.38);
  const nWall = Math.floor(nTotal * 0.32);
  const nOrbs = nTotal - nFg - nSubj - nWall;

  const xyz = new Float32Array(nTotal * 3);
  const scales = new Float32Array(nTotal * 3);
  const quats = new Float32Array(nTotal * 4);
  const opacities = new Float32Array(nTotal);
  const rgb = new Float32Array(nTotal * 3);

  let idx = 0;

  // 1. Near foreground occlusion pillars (z ~ 1.35 m) — stress-tests 3D partial occlusion vs 2.5D halos!
  for (let i = 0; i < nFg; i++, idx++) {
    const side = rng() < 0.5 ? -1.0 : 1.0;
    const x = side * (0.31 + rng() * 0.24);
    const y = (rng() - 0.5) * 1.32;
    const z = 1.35 + randNormal(rng) * 0.03;
    const stripe = 0.5 + 0.5 * Math.sin(y * 18.0);
    xyz[idx * 3 + 0] = x;
    xyz[idx * 3 + 1] = y;
    xyz[idx * 3 + 2] = z;
    scales[idx * 3 + 0] = 0.024;
    scales[idx * 3 + 1] = 0.024;
    scales[idx * 3 + 2] = 0.024;
    quats[idx * 4 + 0] = 1.0;
    opacities[idx] = 0.95;
    rgb[idx * 3 + 0] = 0.10 + 0.11 * stripe;
    rgb[idx * 3 + 1] = 0.25 + 0.19 * stripe;
    rgb[idx * 3 + 2] = 0.23 + 0.13 * (1.0 - stripe);
  }

  // 2. Midground sharp hero subject (z ~ 2.40 m): iridescent trefoil torus-knot sculpture
  for (let i = 0; i < nSubj; i++, idx++) {
    const t = rng() * Math.PI * 2.0;
    const u = rng() * Math.PI * 2.0;
    const rTube = 0.135 + 0.032 * Math.sin(6.0 * t);
    const cx = (0.38 + 0.15 * Math.cos(3.0 * t)) * Math.cos(2.0 * t);
    const cy = (0.38 + 0.15 * Math.cos(3.0 * t)) * Math.sin(2.0 * t);
    const cz = 0.18 * Math.sin(3.0 * t);
    const hueA = 0.5 + 0.5 * Math.cos(2.0 * t);
    const hueB = 0.5 + 0.5 * Math.sin(3.0 * t + 0.8);
    xyz[idx * 3 + 0] = cx + rTube * Math.cos(u) * Math.cos(2.0 * t) + randNormal(rng) * 0.006;
    xyz[idx * 3 + 1] = cy + rTube * Math.cos(u) * Math.sin(2.0 * t) + randNormal(rng) * 0.006;
    xyz[idx * 3 + 2] = 2.40 + cz + rTube * Math.sin(u) + randNormal(rng) * 0.006;
    scales[idx * 3 + 0] = 0.016;
    scales[idx * 3 + 1] = 0.016;
    scales[idx * 3 + 2] = 0.016;
    quats[idx * 4 + 0] = 1.0;
    opacities[idx] = 0.96;
    rgb[idx * 3 + 0] = 0.25 + 0.68 * hueA;
    rgb[idx * 3 + 1] = 0.30 + 0.52 * hueB;
    rgb[idx * 3 + 2] = 0.22 + 0.66 * (1.0 - hueA);
  }

  // 3. Textured charcoal studio backdrop wall (z ~ 4.60 m)
  for (let i = 0; i < nWall; i++, idx++) {
    const wx = (rng() - 0.5) * 5.6;
    const wy = (rng() - 0.5) * 3.6;
    const wz = 4.60 + randNormal(rng) * 0.04;
    const chk = ((((Math.floor(wx * 2.5) + Math.floor(wy * 2.5)) % 2) + 2) % 2) * 0.075;
    xyz[idx * 3 + 0] = wx;
    xyz[idx * 3 + 1] = wy;
    xyz[idx * 3 + 2] = wz;
    scales[idx * 3 + 0] = 0.095;
    scales[idx * 3 + 1] = 0.095;
    scales[idx * 3 + 2] = 0.045;
    quats[idx * 4 + 0] = 1.0;
    opacities[idx] = 0.94;
    rgb[idx * 3 + 0] = 0.075 + chk;
    rgb[idx * 3 + 1] = 0.088 + chk * 1.1;
    rgb[idx * 3 + 2] = 0.120 + chk * 1.3;
  }

  // 4. Distant glowing linear-HDR bokeh light orbs (z ~ 4.5 - 6.0 m)
  const palette = [
    [1.0, 0.78, 0.28], // tungsten gold
    [0.24, 0.86, 1.0], // cinema cyan
    [1.0, 0.33, 0.66], // neon magenta
    [0.95, 0.98, 1.0], // cool specular white
    [1.0, 0.52, 0.16], // warm amber
  ];
  const nClusters = 38;
  const cxArr = new Float32Array(nClusters);
  const cyArr = new Float32Array(nClusters);
  const czArr = new Float32Array(nClusters);
  const ccArr = [];
  for (let c = 0; c < nClusters; c++) {
    cxArr[c] = (rng() - 0.5) * 4.2;
    cyArr[c] = (rng() - 0.5) * 2.45;
    czArr[c] = 4.55 + rng() * 1.45;
    ccArr.push(palette[Math.floor(rng() * palette.length)]);
  }
  const hdrGain = 5.5;
  for (let i = 0; i < nOrbs; i++, idx++) {
    const cid = Math.floor(rng() * nClusters);
    const col = ccArr[cid];
    xyz[idx * 3 + 0] = cxArr[cid] + randNormal(rng) * 0.022;
    xyz[idx * 3 + 1] = cyArr[cid] + randNormal(rng) * 0.022;
    xyz[idx * 3 + 2] = czArr[cid] + randNormal(rng) * 0.022;
    scales[idx * 3 + 0] = 0.026;
    scales[idx * 3 + 1] = 0.026;
    scales[idx * 3 + 2] = 0.026;
    quats[idx * 4 + 0] = 1.0;
    opacities[idx] = 0.98;
    rgb[idx * 3 + 0] = col[0] * hdrGain;
    rgb[idx * 3 + 1] = col[1] * hdrGain;
    rgb[idx * 3 + 2] = col[2] * hdrGain;
  }

  const gpu = packGpuTextures(nTotal, xyz, scales, quats, opacities, rgb);
  return {
    id: "optical_bench",
    title: "Optical Bokeh Bench (Built-in HDR)",
    count: nTotal,
    xyz,
    ...gpu,
    isLinearHdr: true,
    eye: [0.0, 0.0, 0.0],
    target: [0.0, 0.0, 2.40],
    up: [0.0, -1.0, 0.0],
    orbitRadius: 2.40,
    defaultFocusDepth: 2.40,
    focusMin: 0.95,
    focusMax: 6.50,
    sceneToMm: 1000.0,
    focalMm: 50.0,
    defaultLens: "canon_ef50_f18",
    defaultFNumber: 1.8,
    exposure: 1.0,
  };
}

export function parseSplatBuffer(buffer, meta = {}) {
  const byteLen = buffer.byteLength;
  const rowBytes = 32;
  const rawCount = Math.floor(byteLen / rowBytes);
  if (rawCount <= 0) throw new Error("Empty or invalid .splat file");

  const count = Math.min(rawCount, MAX_WEB_SPLATS);
  const f32 = new Float32Array(buffer);
  const u8 = new Uint8Array(buffer);

  const xyz = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const quats = new Float32Array(count * 4);
  const opacities = new Float32Array(count);
  const rgb = new Float32Array(count * 3);

  for (let i = 0; i < count; i++) {
    const fBase = i * 8;
    const bBase = i * 32;
    xyz[i * 3 + 0] = f32[fBase + 0];
    xyz[i * 3 + 1] = f32[fBase + 1];
    xyz[i * 3 + 2] = f32[fBase + 2];

    scales[i * 3 + 0] = Math.max(1e-5, Math.min(f32[fBase + 3], 10.0));
    scales[i * 3 + 1] = Math.max(1e-5, Math.min(f32[fBase + 4], 10.0));
    scales[i * 3 + 2] = Math.max(1e-5, Math.min(f32[fBase + 5], 10.0));

    rgb[i * 3 + 0] = u8[bBase + 24] / 255.0;
    rgb[i * 3 + 1] = u8[bBase + 25] / 255.0;
    rgb[i * 3 + 2] = u8[bBase + 26] / 255.0;
    opacities[i] = u8[bBase + 27] / 255.0;

    quats[i * 4 + 0] = (u8[bBase + 28] - 128) / 128.0;
    quats[i * 4 + 1] = (u8[bBase + 29] - 128) / 128.0;
    quats[i * 4 + 2] = (u8[bBase + 30] - 128) / 128.0;
    quats[i * 4 + 3] = (u8[bBase + 31] - 128) / 128.0;
  }

  const auto = meta.eye ? null : estimateAutoCamera(count, xyz, opacities);
  const gpu = packGpuTextures(count, xyz, scales, quats, opacities, rgb);

  return {
    id: meta.id || "custom_splat",
    title: meta.title || "Custom .splat Scene",
    count,
    truncatedFrom: rawCount > count ? rawCount : null,
    xyz,
    ...gpu,
    isLinearHdr: Boolean(meta.is_linear_hdr ?? false),
    eye: meta.eye || auto.eye,
    target: meta.target || auto.target,
    up: meta.up || auto.up,
    orbitRadius: meta.orbit_radius || auto.orbitRadius,
    defaultFocusDepth: meta.default_focus_depth || auto.defaultFocusDepth,
    focusMin: meta.focus_min || auto.focusMin,
    focusMax: meta.focus_max || auto.focusMax,
    sceneToMm: meta.scene_to_mm || auto.sceneToMm,
    focalMm: meta.focal_mm || 45.0,
    defaultLens: meta.default_lens || "canon_ef50_f18",
    defaultFNumber: meta.default_f_number || 1.8,
    exposure: meta.exposure ?? 1.0,
  };
}

function estimateAutoCamera(count, xyz, opacities) {
  const step = Math.max(1, Math.floor(count / 8000));
  const xs = [], ys = [], zs = [];
  for (let i = 0; i < count; i += step) {
    if (opacities[i] < 0.25) continue;
    xs.push(xyz[i * 3 + 0]);
    ys.push(xyz[i * 3 + 1]);
    zs.push(xyz[i * 3 + 2]);
  }
  if (xs.length < 32) {
    return {
      eye: [0, 0, -4],
      target: [0, 0, 0],
      up: [0, -1, 0],
      orbitRadius: 4.0,
      defaultFocusDepth: 4.0,
      focusMin: 0.5,
      focusMax: 16.0,
      sceneToMm: 500.0,
    };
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
  const orbitRadius = diag * 1.35;
  const up = [0, -1, 0];
  const eye = [center[0] + orbitRadius * 0.45, center[1] - orbitRadius * 0.18, center[2] - orbitRadius * 0.88];
  const defaultFocusDepth = Math.hypot(eye[0] - center[0], eye[1] - center[1], eye[2] - center[2]);
  return {
    eye,
    target: center,
    up,
    orbitRadius: defaultFocusDepth,
    defaultFocusDepth,
    focusMin: Math.max(0.15, defaultFocusDepth * 0.2),
    focusMax: defaultFocusDepth * 3.5,
    sceneToMm: Math.min(5000.0, Math.max(50.0, 2000.0 / Math.max(defaultFocusDepth, 0.1))),
  };
}

const PLY_TYPE_SIZE = {
  char: 1, int8: 1, uchar: 1, uint8: 1,
  short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4, float: 4, float32: 4,
  double: 8, float64: 8,
};

function readPlyProp(view, offset, type) {
  switch (type) {
    case "float": case "float32": return view.getFloat32(offset, true);
    case "double": case "float64": return view.getFloat64(offset, true);
    case "uchar": case "uint8": return view.getUint8(offset);
    case "char": case "int8": return view.getInt8(offset);
    case "ushort": case "uint16": return view.getUint16(offset, true);
    case "short": case "int16": return view.getInt16(offset, true);
    case "uint": case "uint32": return view.getUint32(offset, true);
    case "int": case "int32": return view.getInt32(offset, true);
    default: return 0;
  }
}

export function parsePlyBuffer(buffer, name = "Dropped PLY") {
  const bytes = new Uint8Array(buffer);
  const decoder = new TextDecoder("ascii");
  const headText = decoder.decode(bytes.subarray(0, Math.min(bytes.length, 65536)));
  const endIdx = headText.indexOf("end_header");
  if (endIdx < 0) throw new Error("Invalid PLY file: missing end_header");

  // Exact byte offset right after end_header newline
  let headerEnd = endIdx + "end_header".length;
  if (bytes[headerEnd] === 13 && bytes[headerEnd + 1] === 10) headerEnd += 2;
  else headerEnd += 1;

  const lines = headText.slice(0, endIdx).split(/\r?\n/);
  let format = "binary_little_endian";
  let vertexCount = 0;
  let inVertex = false;
  const props = [];
  let rowSize = 0;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;
    const parts = line.split(/\s+/);
    if (parts[0] === "format") {
      format = parts[1];
    } else if (parts[0] === "element") {
      inVertex = parts[1] === "vertex";
      if (inVertex) vertexCount = parseInt(parts[2], 10);
    } else if (parts[0] === "property" && inVertex && parts[1] !== "list") {
      const pType = parts[1];
      const pName = parts[2];
      const pSize = PLY_TYPE_SIZE[pType] || 4;
      props.push({ name: pName, type: pType, offset: rowSize, size: pSize });
      rowSize += pSize;
    }
  }

  if (vertexCount <= 0) throw new Error("PLY contains 0 vertices");
  if (format !== "binary_little_endian" && format !== "ascii") {
    throw new Error(`Unsupported PLY format: ${format}`);
  }

  const pMap = Object.fromEntries(props.map((p) => [p.name, p]));
  const hasDC = pMap.f_dc_0 && pMap.f_dc_1 && pMap.f_dc_2;
  const hasRGB = pMap.red && pMap.green && pMap.blue;
  const hasS0 = pMap.scale_0 && pMap.scale_1;
  const hasS2 = Boolean(pMap.scale_2);
  const hasRot = pMap.rot_0 && pMap.rot_1 && pMap.rot_2 && pMap.rot_3;
  const isStd3DGS = Boolean(hasDC && hasS0);

  const stride = vertexCount > MAX_WEB_SPLATS ? Math.ceil(vertexCount / MAX_WEB_SPLATS) : 1;
  const outMax = Math.ceil(vertexCount / stride);

  const xyz = new Float32Array(outMax * 3);
  const scales = new Float32Array(outMax * 3);
  const quats = new Float32Array(outMax * 4);
  const opacities = new Float32Array(outMax);
  const rgb = new Float32Array(outMax * 3);

  let outCount = 0;
  if (format === "binary_little_endian") {
    const view = new DataView(buffer, headerEnd);
    for (let i = 0; i < vertexCount; i += stride) {
      const base = i * rowSize;
      if (base + rowSize > view.byteLength) break;
      const x = readPlyProp(view, base + pMap.x.offset, pMap.x.type);
      const y = readPlyProp(view, base + pMap.y.offset, pMap.y.type);
      const z = readPlyProp(view, base + pMap.z.offset, pMap.z.type);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;

      let op = 0.9;
      if (pMap.opacity) {
        const raw = readPlyProp(view, base + pMap.opacity.offset, pMap.opacity.type);
        op = isStd3DGS ? 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, raw)))) : Math.max(0, Math.min(1, raw));
      }
      if (!Number.isFinite(op) || op < 0.01) continue;

      xyz[outCount * 3 + 0] = x;
      xyz[outCount * 3 + 1] = y;
      xyz[outCount * 3 + 2] = z;
      opacities[outCount] = op;

      if (hasDC) {
        const r = Math.max(0, Math.min(1, 0.5 + _C0 * readPlyProp(view, base + pMap.f_dc_0.offset, pMap.f_dc_0.type)));
        const g = Math.max(0, Math.min(1, 0.5 + _C0 * readPlyProp(view, base + pMap.f_dc_1.offset, pMap.f_dc_1.type)));
        const b = Math.max(0, Math.min(1, 0.5 + _C0 * readPlyProp(view, base + pMap.f_dc_2.offset, pMap.f_dc_2.type)));
        rgb[outCount * 3 + 0] = r; rgb[outCount * 3 + 1] = g; rgb[outCount * 3 + 2] = b;
      } else if (hasRGB) {
        let r = readPlyProp(view, base + pMap.red.offset, pMap.red.type);
        let g = readPlyProp(view, base + pMap.green.offset, pMap.green.type);
        let b = readPlyProp(view, base + pMap.blue.offset, pMap.blue.type);
        if (pMap.red.type === "uchar" || pMap.red.type === "uint8" || r > 1.5 || g > 1.5 || b > 1.5) {
          r /= 255.0; g /= 255.0; b /= 255.0;
        }
        rgb[outCount * 3 + 0] = Math.max(0, Math.min(1, r));
        rgb[outCount * 3 + 1] = Math.max(0, Math.min(1, g));
        rgb[outCount * 3 + 2] = Math.max(0, Math.min(1, b));
      } else {
        rgb[outCount * 3 + 0] = 0.6; rgb[outCount * 3 + 1] = 0.6; rgb[outCount * 3 + 2] = 0.6;
      }

      if (hasS0) {
        const s0 = Math.exp(Math.max(-16, Math.min(6, readPlyProp(view, base + pMap.scale_0.offset, pMap.scale_0.type))));
        const s1 = Math.exp(Math.max(-16, Math.min(6, readPlyProp(view, base + pMap.scale_1.offset, pMap.scale_1.type))));
        const s2 = hasS2
          ? Math.exp(Math.max(-16, Math.min(6, readPlyProp(view, base + pMap.scale_2.offset, pMap.scale_2.type))))
          : Math.max(1e-5, Math.min(s0, s1) * 0.05);
        scales[outCount * 3 + 0] = s0; scales[outCount * 3 + 1] = s1; scales[outCount * 3 + 2] = s2;
      } else {
        scales[outCount * 3 + 0] = 0.025; scales[outCount * 3 + 1] = 0.025; scales[outCount * 3 + 2] = 0.025;
      }

      if (hasRot) {
        quats[outCount * 4 + 0] = readPlyProp(view, base + pMap.rot_0.offset, pMap.rot_0.type);
        quats[outCount * 4 + 1] = readPlyProp(view, base + pMap.rot_1.offset, pMap.rot_1.type);
        quats[outCount * 4 + 2] = readPlyProp(view, base + pMap.rot_2.offset, pMap.rot_2.type);
        quats[outCount * 4 + 3] = readPlyProp(view, base + pMap.rot_3.offset, pMap.rot_3.type);
      } else {
        quats[outCount * 4 + 0] = 1.0;
      }

      outCount++;
    }
  } else {
    // ASCII fallback
    const bodyText = new TextDecoder("ascii").decode(bytes.subarray(headerEnd));
    const rows = bodyText.split(/\r?\n/);
    const idxOf = (nm) => props.findIndex((p) => p.name === nm);
    const ix = idxOf("x"), iy = idxOf("y"), iz = idxOf("z");
    const iop = idxOf("opacity");
    const id0 = idxOf("f_dc_0"), id1 = idxOf("f_dc_1"), id2 = idxOf("f_dc_2");
    const ir = idxOf("red"), ig = idxOf("green"), ib = idxOf("blue");
    const is0 = idxOf("scale_0"), is1 = idxOf("scale_1"), is2 = idxOf("scale_2");
    const iq0 = idxOf("rot_0"), iq1 = idxOf("rot_1"), iq2 = idxOf("rot_2"), iq3 = idxOf("rot_3");
    for (let i = 0; i < Math.min(rows.length, vertexCount); i += stride) {
      const cols = rows[i].trim().split(/\s+/);
      if (cols.length < props.length) continue;
      const x = parseFloat(cols[ix]), y = parseFloat(cols[iy]), z = parseFloat(cols[iz]);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      let op = 0.9;
      if (iop >= 0) {
        const raw = parseFloat(cols[iop]);
        op = isStd3DGS ? 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, raw)))) : Math.max(0, Math.min(1, raw));
      }
      xyz[outCount * 3 + 0] = x; xyz[outCount * 3 + 1] = y; xyz[outCount * 3 + 2] = z;
      opacities[outCount] = op;
      if (id0 >= 0 && id1 >= 0 && id2 >= 0) {
        rgb[outCount * 3 + 0] = Math.max(0, Math.min(1, 0.5 + _C0 * parseFloat(cols[id0])));
        rgb[outCount * 3 + 1] = Math.max(0, Math.min(1, 0.5 + _C0 * parseFloat(cols[id1])));
        rgb[outCount * 3 + 2] = Math.max(0, Math.min(1, 0.5 + _C0 * parseFloat(cols[id2])));
      } else if (ir >= 0 && ig >= 0 && ib >= 0) {
        let r = parseFloat(cols[ir]), g = parseFloat(cols[ig]), b = parseFloat(cols[ib]);
        if (r > 1.5 || g > 1.5 || b > 1.5) { r /= 255.0; g /= 255.0; b /= 255.0; }
        rgb[outCount * 3 + 0] = Math.max(0, Math.min(1, r));
        rgb[outCount * 3 + 1] = Math.max(0, Math.min(1, g));
        rgb[outCount * 3 + 2] = Math.max(0, Math.min(1, b));
      }
      if (is0 >= 0 && is1 >= 0) {
        const s0 = Math.exp(Math.max(-16, Math.min(6, parseFloat(cols[is0]))));
        const s1 = Math.exp(Math.max(-16, Math.min(6, parseFloat(cols[is1]))));
        const s2 = is2 >= 0 ? Math.exp(Math.max(-16, Math.min(6, parseFloat(cols[is2])))) : Math.max(1e-5, Math.min(s0, s1) * 0.05);
        scales[outCount * 3 + 0] = s0; scales[outCount * 3 + 1] = s1; scales[outCount * 3 + 2] = s2;
      } else {
        scales[outCount * 3 + 0] = 0.025; scales[outCount * 3 + 1] = 0.025; scales[outCount * 3 + 2] = 0.025;
      }
      if (iq0 >= 0 && iq1 >= 0 && iq2 >= 0 && iq3 >= 0) {
        quats[outCount * 4 + 0] = parseFloat(cols[iq0]);
        quats[outCount * 4 + 1] = parseFloat(cols[iq1]);
        quats[outCount * 4 + 2] = parseFloat(cols[iq2]);
        quats[outCount * 4 + 3] = parseFloat(cols[iq3]);
      } else {
        quats[outCount * 4 + 0] = 1.0;
      }
      outCount++;
    }
  }

  if (outCount === 0) throw new Error("No valid Gaussians found in PLY");

  const xyzF = xyz.subarray(0, outCount * 3);
  const scF = scales.subarray(0, outCount * 3);
  const qF = quats.subarray(0, outCount * 4);
  const opF = opacities.subarray(0, outCount);
  const rgbF = rgb.subarray(0, outCount * 3);

  const auto = estimateAutoCamera(outCount, xyzF, opF);
  const gpu = packGpuTextures(outCount, xyzF, scF, qF, opF, rgbF);

  return {
    id: "custom_ply",
    title: name,
    count: outCount,
    truncatedFrom: vertexCount > outCount ? vertexCount : null,
    xyz: xyzF,
    ...gpu,
    isLinearHdr: false,
    eye: auto.eye,
    target: auto.target,
    up: auto.up,
    orbitRadius: auto.orbitRadius,
    defaultFocusDepth: auto.defaultFocusDepth,
    focusMin: auto.focusMin,
    focusMax: auto.focusMax,
    sceneToMm: auto.sceneToMm,
    focalMm: 45.0,
    defaultLens: "canon_ef50_f18",
    defaultFNumber: 1.8,
    exposure: 1.0,
  };
}

export function buildLookAtViewMat(eye, target, upHint) {
  // Returns OpenCV 4x4 row-major world-to-camera matrix (+x right, +y down, +z forward)
  const fwd = normalize3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
  let right = cross3(fwd, upHint);
  if (Math.hypot(right[0], right[1], right[2]) < 1e-5) {
    right = cross3(fwd, [0, 0, 1]);
  }
  right = normalize3(right);
  const down = normalize3(cross3(fwd, right));

  // Rows of R are right, down, fwd; t = -R * eye
  return new Float32Array([
    right[0], right[1], right[2], -(right[0] * eye[0] + right[1] * eye[1] + right[2] * eye[2]),
    down[0],  down[1],  down[2],  -(down[0] * eye[0]  + down[1] * eye[1]  + down[2] * eye[2]),
    fwd[0],   fwd[1],   fwd[2],   -(fwd[0] * eye[0]   + fwd[1] * eye[1]   + fwd[2] * eye[2]),
    0, 0, 0, 1,
  ]);
}
