// OpenLensGS Pure-Browser Route B Controller (PlayCanvas Engine 2.25.0 + SOG v2 + FastPolyLens-v3)
import { LENS_BY_ID, LENS_CATALOG, LensLibrary } from "./lenses.js";
import { OpenLensOpticalPass } from "./optical_pass.js";
import { PlayCanvasBackend } from "./playcanvas_backend.js";

const $ = (id) => document.getElementById(id);

const F_STOPS = [1.2, 1.4, 1.8, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0];
const F_MIN_GLOBAL = 1.2;
const F_MAX_GLOBAL = 16.0;

function fToSlider(f) {
  return Math.max(0, Math.min(1, Math.log(f / F_MIN_GLOBAL) / Math.log(F_MAX_GLOBAL / F_MIN_GLOBAL)));
}
function sliderToF(v) {
  return F_MIN_GLOBAL * Math.pow(F_MAX_GLOBAL / F_MIN_GLOBAL, Math.max(0, Math.min(1, v)));
}

function norm3(v) {
  const n = Math.hypot(v[0], v[1], v[2]) || 1.0;
  return [v[0] / n, v[1] / n, v[2] / n];
}
function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function add3(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function mul3(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function rotateAroundAxis(v, axis, rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  const k = norm3(axis);
  const kv = dot3(k, v);
  const cx = cross3(k, v);
  return [
    v[0] * c + cx[0] * s + k[0] * kv * (1 - c),
    v[1] * c + cx[1] * s + k[1] * kv * (1 - c),
    v[2] * c + cx[2] * s + k[2] * kv * (1 - c),
  ];
}

const state = {
  sceneId: "pano_barbershop",
  width: 1280,
  height: 720,
  tier: "balanced",
  lensId: "canon_ef50_f18",
  fNumber: 1.8,
  focalMm: 30.0,
  focusDepth: 1.84,
  irisBlades: 0,
  exposureEv: 0.0,
  tonemap: "aces",
  autoRefine: true,
  splitEnabled: false,
  leftMode: 0,  // Pinhole 3DGS
  rightMode: 2, // OpenLensGS 3D
  splitPos: 0.5,
  yawRad: 0,
  pitchRad: 0,
  dolly: 1.0,
  panX: 0,
  panY: 0,
};

let lensLib = null;
let backend = null;
let opticalPass = null;
let manifestScenes = [];
let currentScene = null;
let dirty = true;
let smoothFps = 0;
let toastTimer = null;
let reticleTimer = null;
let lastStats = {
  frameMs: 0,
  slabMs: 0,
  lensMs: 0,
  currentSpp: 0,
  targetSpp: 144,
  numSlabs: 14,
  numSplats: 0,
  sortVersion: 0,
};

function showToast(msg, ms = 2400) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), ms);
}

function showLoading(title, sub = "", pct = 0) {
  $("loadTitle").textContent = title;
  $("loadSub").textContent = sub;
  $("loadFill").style.width = `${Math.max(0, Math.min(100, pct))}%`;
  $("loadOverlay").classList.add("show");
}
function hideLoading() {
  $("loadOverlay").classList.remove("show");
}

function updateIrisSvg() {
  const svg = $("irisSvg");
  const rOuter = 44;
  const tOpen = 1.0 - fToSlider(state.fNumber);
  const rHole = 7.5 + 31.0 * Math.pow(tOpen, 0.72);
  const blades = state.irisBlades;

  let holePath = "";
  if (blades < 5) {
    holePath = `<circle cx="0" cy="0" r="${rHole.toFixed(1)}" fill="#050608" stroke="#e5a93b" stroke-width="1.6"/>`;
  } else {
    const pts = [];
    for (let i = 0; i < blades; i++) {
      const a = (i / blades) * Math.PI * 2 - Math.PI / 2;
      pts.push(`${(rHole * Math.cos(a)).toFixed(1)},${(rHole * Math.sin(a)).toFixed(1)}`);
    }
    holePath = `<polygon points="${pts.join(" ")}" fill="#050608" stroke="#e5a93b" stroke-width="1.6"/>`;
  }

  let lines = "";
  const nLines = blades >= 5 ? blades : 9;
  for (let i = 0; i < nLines; i++) {
    const a = (i / nLines) * Math.PI * 2 - Math.PI / 2;
    const x1 = rHole * Math.cos(a);
    const y1 = rHole * Math.sin(a);
    const a2 = a + 0.52;
    const x2 = rOuter * Math.cos(a2);
    const y2 = rOuter * Math.sin(a2);
    lines += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#3a4259" stroke-width="1.3"/>`;
  }

  svg.innerHTML = `<circle cx="0" cy="0" r="${rOuter}" fill="#171a23" stroke="#2f3649" stroke-width="1.5"/>${lines}${holePath}`;
}

function renderLensCards() {
  const grid = $("lensGrid");
  grid.innerHTML = "";
  LENS_CATALOG.forEach((c, idx) => {
    const btn = document.createElement("button");
    btn.className = "lens-card" + (c.id === state.lensId ? " active" : "");
    btn.dataset.lens = c.id;
    btn.innerHTML = `
      <div class="lc-top">
        <span class="lc-name">${c.short}</span>
        <span class="lc-dot" style="background:${c.accent}"></span>
      </div>
      <span class="lc-meta">${idx + 1} · ${c.focal_mm}mm f/${c.min_f} · ${c.tag}</span>
    `;
    btn.addEventListener("click", () => selectLens(c.id));
    grid.appendChild(btn);
  });
}

function renderFstopPills() {
  const wrap = $("fstopPills");
  wrap.innerHTML = "";
  F_STOPS.forEach((f) => {
    const b = document.createElement("button");
    b.className = "fstop-pill" + (Math.abs(state.fNumber - f) < 0.08 ? " active" : "");
    b.textContent = `f/${f}`;
    b.addEventListener("click", () => {
      state.fNumber = f;
      syncOpticsUI();
      dirty = true;
    });
    wrap.appendChild(b);
  });
}

function syncOpticsUI() {
  const meta = LENS_BY_ID[state.lensId];
  $("slFnum").value = fToSlider(state.fNumber).toFixed(3);
  $("valFnum").textContent = `f/${state.fNumber.toFixed(1)}`;
  $("valFocal").textContent = `${Math.round(state.focalMm)} mm`;
  $("slFocal").value = String(Math.round(state.focalMm));
  $("valFocus").textContent = `${state.focusDepth.toFixed(2)} u`;
  $("hudLens").textContent = `${Math.round(state.focalMm)}mm f/${state.fNumber.toFixed(1)}`;
  $("hudFocus").textContent = `${state.focusDepth.toFixed(2)} u`;
  $("opticsReadout").textContent = `${Math.round(state.focalMm)}mm f/${state.fNumber.toFixed(1)}`;
  $("lensTag").textContent = meta.tag;
  $("lensDesc").textContent = meta.desc;
  $("valExp").textContent = `${state.exposureEv >= 0 ? "+" : ""}${state.exposureEv.toFixed(2)} EV`;

  if (currentScene) {
    const fMin = currentScene.focusMin;
    const fMax = currentScene.focusMax;
    const t = Math.log(Math.max(state.focusDepth, fMin) / fMin) / Math.log(fMax / fMin);
    $("slFocus").value = Math.max(0, Math.min(1, t)).toFixed(3);
  }

  document.querySelectorAll(".lens-card").forEach((el) => {
    el.classList.toggle("active", el.dataset.lens === state.lensId);
  });
  document.querySelectorAll("#irisGroup .pill-btn").forEach((el) => {
    el.classList.toggle("active", parseInt(el.dataset.blades, 10) === state.irisBlades);
  });
  renderFstopPills();
  updateIrisSvg();
}

function selectLens(lensId) {
  const meta = LENS_BY_ID[lensId];
  if (!meta) return;
  state.lensId = lensId;
  state.focalMm = meta.focal_mm;
  state.fNumber = meta.default_f;
  state.irisBlades = meta.default_blades;
  syncOpticsUI();
  dirty = true;
}

function computeCurrentCameraPose() {
  const sc = currentScene;
  const baseTarget = sc.target;
  const baseEye = sc.eye;
  const up = norm3(sc.up);
  let offset = sub3(baseEye, baseTarget);
  const baseDist = Math.hypot(offset[0], offset[1], offset[2]) || sc.orbitRadius || 2.4;

  offset = rotateAroundAxis(offset, up, state.yawRad);
  const fwd = norm3(mul3(offset, -1));
  let right = cross3(fwd, up);
  if (Math.hypot(right[0], right[1], right[2]) < 1e-4) right = [1, 0, 0];
  right = norm3(right);
  const clampedPitch = Math.max(-1.15, Math.min(1.15, state.pitchRad));
  offset = rotateAroundAxis(offset, right, clampedPitch);

  const curDist = Math.max(0.25, baseDist * state.dolly);
  const offsetNorm = norm3(offset);
  const camUp = norm3(cross3(right, norm3(mul3(offsetNorm, -1))));
  const panShift = add3(mul3(right, state.panX * baseDist), mul3(camUp, state.panY * baseDist));
  const target = add3(baseTarget, panShift);
  const eye = add3(target, mul3(offsetNorm, curDist));
  return { eye, target, up };
}

function activateSceneMeta(sceneMeta) {
  currentScene = sceneMeta;
  state.sceneId = sceneMeta.id;
  state.yawRad = 0;
  state.pitchRad = 0;
  state.dolly = 1.0;
  state.panX = 0;
  state.panY = 0;
  state.focusDepth = sceneMeta.defaultFocusDepth;
  state.focalMm = sceneMeta.focalMm || 38.0;
  state.exposureEv = sceneMeta.exposure ? Math.log2(sceneMeta.exposure) : 0.0;
  if (sceneMeta.defaultLens && LENS_BY_ID[sceneMeta.defaultLens]) {
    state.lensId = sceneMeta.defaultLens;
    state.fNumber = sceneMeta.defaultFNumber || LENS_BY_ID[sceneMeta.defaultLens].default_f;
    state.irisBlades = LENS_BY_ID[sceneMeta.defaultLens].default_blades;
  }
  $("slExp").value = state.exposureEv.toFixed(2);
  $("hudGs").textContent = sceneMeta.count >= 1e6
    ? `${(sceneMeta.count / 1e6).toFixed(2)}M`
    : `${(sceneMeta.count / 1000).toFixed(0)}k`;
  const shLabel = sceneMeta.shBands > 0 ? `SH${sceneMeta.shBands}` : "RGB";
  $("sceneMeta").textContent = `${$("hudGs").textContent} · ${shLabel}`;
  opticalPass.resetAccum();
  syncOpticsUI();
  dirty = true;
}

async function loadSceneById(id) {
  const entry = manifestScenes.find((s) => s.id === id);
  if (!entry) return;
  try {
    showLoading(`Loading ${entry.title}…`, "Downloading PlayCanvas SOG v2 (Full SH3)", 8);
    const meta = await backend.loadScene(
      `./scenes/${entry.file}`,
      entry.file,
      entry,
      (received, total) => {
        const pct = Math.min(90, Math.round((received / total) * 90));
        showLoading(`Loading ${entry.title}…`, `${(received / 1e6).toFixed(2)} / ${(total / 1e6).toFixed(2)} MB`, pct);
      }
    );
    showLoading(`Decoding ${entry.title}…`, "Preparing WebP textures & Web Worker sorter", 94);
    activateSceneMeta(meta);
    hideLoading();
    const label = meta.count >= 1e6 ? `${(meta.count / 1e6).toFixed(2)}M` : `${(meta.count / 1000).toFixed(0)}k`;
    showToast(`Loaded ${meta.title} (${label} SH3 splats)`);
  } catch (err) {
    hideLoading();
    console.error(err);
    showToast(`Load error: ${err.message}`, 4500);
  }
}

async function handleUserFile(file) {
  const name = file.name || "custom_scene";
  const lower = name.toLowerCase();
  if (!lower.endsWith(".sog") && !lower.endsWith(".ply") && !lower.endsWith(".splat")) {
    showToast("Please drop a .sog, .ply, or .splat file", 3200);
    return;
  }
  try {
    showLoading(`Parsing ${name}…`, `${(file.size / 1e6).toFixed(1)} MB · 100% local in browser`, 45);
    const meta = await backend.loadLocalFile(file);
    hideLoading();
    const sel = $("sceneSelect");
    const opt = document.createElement("option");
    opt.value = meta.id;
    const lbl = meta.count >= 1e6 ? `${(meta.count / 1e6).toFixed(2)}M` : `${(meta.count / 1000).toFixed(0)}k`;
    opt.textContent = `${name} (Local · ${lbl})`;
    sel.appendChild(opt);
    sel.value = meta.id;
    manifestScenes.push(meta);
    activateSceneMeta(meta);
    showToast(`Loaded local scene: ${name} (${lbl} splats)`);
  } catch (err) {
    hideLoading();
    console.error(err);
    showToast(`Failed to parse ${name}: ${err.message}`, 4500);
  }
}

function bindControls() {
  document.querySelectorAll("#tierGroup .pill-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#tierGroup .pill-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.tier = b.dataset.tier;
      dirty = true;
    });
  });

  document.querySelectorAll("#irisGroup .pill-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.irisBlades = parseInt(b.dataset.blades, 10);
      syncOpticsUI();
      dirty = true;
    });
  });

  document.querySelectorAll("#tmGroup .pill-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#tmGroup .pill-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.tonemap = b.dataset.tm;
      dirty = true;
    });
  });

  $("slFnum").addEventListener("input", (e) => {
    state.fNumber = sliderToF(parseFloat(e.target.value));
    syncOpticsUI();
    dirty = true;
  });
  $("slFocus").addEventListener("input", (e) => {
    if (!currentScene) return;
    const t = parseFloat(e.target.value);
    state.focusDepth = currentScene.focusMin * Math.pow(currentScene.focusMax / currentScene.focusMin, t);
    syncOpticsUI();
    dirty = true;
  });
  $("slFocal").addEventListener("input", (e) => {
    state.focalMm = parseFloat(e.target.value);
    syncOpticsUI();
    dirty = true;
  });
  $("slExp").addEventListener("input", (e) => {
    state.exposureEv = parseFloat(e.target.value);
    $("valExp").textContent = `${state.exposureEv >= 0 ? "+" : ""}${state.exposureEv.toFixed(2)} EV`;
    dirty = true;
  });
  $("chkRefine").addEventListener("change", (e) => {
    state.autoRefine = e.target.checked;
    dirty = true;
  });
  $("resSelect").addEventListener("change", (e) => {
    const [w, h] = e.target.value.split("x").map((v) => parseInt(v, 10));
    state.width = w;
    state.height = h;
    dirty = true;
  });

  $("sceneSelect").addEventListener("change", (e) => loadSceneById(e.target.value));
  $("btnUpload").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleUserFile(e.target.files[0]);
    e.target.value = "";
  });
  $("btnResetCam").addEventListener("click", () => {
    state.yawRad = 0; state.pitchRad = 0; state.dolly = 1.0; state.panX = 0; state.panY = 0;
    if (currentScene) state.focusDepth = currentScene.defaultFocusDepth;
    syncOpticsUI();
    dirty = true;
  });

  const toggleSplit = () => {
    state.splitEnabled = !state.splitEnabled;
    $("btnSplit").classList.toggle("active", state.splitEnabled);
    $("splitOverlay").classList.toggle("show", state.splitEnabled);
    dirty = true;
  };
  $("btnSplit").addEventListener("click", toggleSplit);
  $("splitLeft").addEventListener("change", (e) => { state.leftMode = parseInt(e.target.value, 10); dirty = true; });
  $("splitRight").addEventListener("change", (e) => { state.rightMode = parseInt(e.target.value, 10); dirty = true; });

  let draggingSplit = false;
  $("splitLine").addEventListener("pointerdown", (e) => {
    draggingSplit = true;
    $("splitLine").setPointerCapture(e.pointerId);
    e.stopPropagation();
  });
  window.addEventListener("pointermove", (e) => {
    if (!draggingSplit) return;
    const rect = $("viewportWrap").getBoundingClientRect();
    state.splitPos = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / Math.max(rect.width, 1)));
    $("splitLine").style.left = `${(state.splitPos * 100).toFixed(2)}%`;
    dirty = true;
  });
  window.addEventListener("pointerup", () => { draggingSplit = false; });

  $("btnSnapshot").addEventListener("click", () => {
    const a = document.createElement("a");
    a.download = `openlensgs_${state.sceneId}_${state.lensId}_f${state.fNumber.toFixed(1)}.png`;
    a.href = $("glCanvas").toDataURL("image/png");
    a.click();
    showToast("Saved PNG snapshot");
  });

  const canvas = $("glCanvas");
  let dragging = false;
  let moved = false;
  let lastX = 0, lastY = 0;

  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    moved = false;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    if (Math.hypot(dx, dy) > 2) moved = true;
    lastX = e.clientX;
    lastY = e.clientY;
    if (e.shiftKey) {
      state.panX -= dx * 0.0018;
      state.panY += dy * 0.0018;
    } else {
      state.yawRad += dx * 0.006;
      state.pitchRad += dy * 0.005;
    }
    dirty = true;
  });
  canvas.addEventListener("pointerup", (e) => {
    if (!dragging) return;
    dragging = false;
    if (!moved && currentScene) {
      const rect = canvas.getBoundingClientRect();
      const uNorm = (e.clientX - rect.left) / Math.max(rect.width, 1);
      const vNorm = (e.clientY - rect.top) / Math.max(rect.height, 1);
      if (uNorm >= 0 && uNorm <= 1 && vNorm >= 0 && vNorm <= 1) {
        const zHit = backend.probeDepth(uNorm, vNorm);
        state.focusDepth = Math.max(currentScene.focusMin, Math.min(currentScene.focusMax, zHit));
        syncOpticsUI();
        dirty = true;
        const ret = $("focusReticle");
        const wRect = $("viewportWrap").getBoundingClientRect();
        ret.style.left = `${e.clientX - wRect.left}px`;
        ret.style.top = `${e.clientY - wRect.top}px`;
        $("focusReticleLbl").textContent = `z = ${state.focusDepth.toFixed(2)} u`;
        ret.classList.add("show");
        clearTimeout(reticleTimer);
        reticleTimer = setTimeout(() => ret.classList.remove("show"), 1300);
      }
    }
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 1.09 : 0.92;
    state.dolly = Math.max(0.28, Math.min(3.5, state.dolly * factor));
    dirty = true;
  }, { passive: false });
  canvas.addEventListener("dblclick", () => $("btnResetCam").click());

  const vp = $("viewportWrap");
  let dragDepth = 0;
  vp.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth++;
    $("dropOverlay").classList.add("show");
  });
  vp.addEventListener("dragover", (e) => e.preventDefault());
  vp.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) $("dropOverlay").classList.remove("show");
  });
  vp.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    $("dropOverlay").classList.remove("show");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleUserFile(file);
  });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "r" || e.key === "R") $("btnResetCam").click();
    else if (e.key === " ") { e.preventDefault(); toggleSplit(); }
    else if (e.key >= "1" && e.key <= "8") {
      const idx = parseInt(e.key, 10) - 1;
      if (LENS_CATALOG[idx]) selectLens(LENS_CATALOG[idx].id);
    }
  });
}

function tick() {
  if (dirty && currentScene && backend && opticalPass) {
    const t0 = performance.now();
    const tier = opticalPass.ensureTargets(state.width, state.height, state.tier);
    const camPose = computeCurrentCameraPose();
    const slabRes = backend.renderSlabsAndPinhole(state, camPose, tier, opticalPass);
    const pinTex = backend.getPinholeGlTextures();

    if (pinTex.rgb && pinTex.depth) {
      const optRes = opticalPass.run(
        state, tier, slabRes.slabKey, backend.slabInvZmm, currentScene,
        pinTex.rgb, pinTex.depth, slabRes.didRaster
      );
      const frameMs = performance.now() - t0;
      const instFps = frameMs > 0.1 ? 1000.0 / frameMs : 999.0;
      smoothFps = smoothFps === 0 ? instFps : smoothFps * 0.8 + instFps * 0.2;
      lastStats = {
        frameMs,
        slabMs: slabRes.slabMs,
        lensMs: optRes.lensMs,
        currentSpp: optRes.currentSpp,
        targetSpp: optRes.targetSpp,
        numSlabs: slabRes.numSlabs,
        numSplats: currentScene.count,
        sortVersion: backend.sortVersion,
      };
      $("hudFps").textContent = smoothFps.toFixed(0);
      $("hudMs").textContent = frameMs.toFixed(1);
      $("refineLbl").textContent = `SPP ${optRes.currentSpp} / ${optRes.targetSpp}`;
      $("refineFill").style.width = `${Math.min(100, Math.round((optRes.currentSpp / Math.max(1, optRes.targetSpp)) * 100))}%`;
      dirty = optRes.hasMore;
    }
  }
  requestAnimationFrame(tick);
}

async function boot() {
  renderLensCards();
  renderFstopPills();
  bindControls();

  try {
    lensLib = new LensLibrary();
    await lensLib.load("./data/fitted_presets.json");

    backend = new PlayCanvasBackend($("glCanvas"));
    backend.onSortUpdated = () => { dirty = true; };
    opticalPass = new OpenLensOpticalPass(backend.gl, lensLib);

    const shortGpu = (backend.gpuName || "WebGL2 GPU").replace(/ANGLE \(|\)|Direct3D11.*|OpenGL Engine/g, "").trim();
    $("gpuText").textContent = shortGpu || "PlayCanvas WebGL2";
    $("gpuLed").className = "gpu-led" + (backend.hasHalfFbo ? "" : " warn");

    const params = new URLSearchParams(location.search);
    const reqScene = params.get("scene");
    const reqLens = params.get("lens");

    const mfResp = await fetch("./scenes/manifest.json");
    if (!mfResp.ok) throw new Error(`Failed to fetch manifest.json (${mfResp.status})`);
    const mf = await mfResp.json();
    if (!mf || !Array.isArray(mf.scenes) || mf.scenes.length === 0) {
      throw new Error("Empty scene manifest");
    }
    manifestScenes = mf.scenes;
    const sel = $("sceneSelect");
    sel.innerHTML = "";
    for (const s of mf.scenes) {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = `${s.title} (${s.size_mb.toFixed(1)} MB)`;
      sel.appendChild(opt);
    }

    const startId = (reqScene && manifestScenes.some((s) => s.id === reqScene))
      ? reqScene
      : manifestScenes[0].id;
    sel.value = startId;
    await loadSceneById(startId);

    if (reqLens && LENS_BY_ID[reqLens]) {
      selectLens(reqLens);
    }

    window.__openlens = {
      state,
      getStats: () => lastStats,
      selectLens,
      loadSceneById,
      probeDepth: (u, v) => backend.probeDepth(u, v),
      setOrbit: (yawRad, pitchRad = 0, dolly = 1.0) => {
        state.yawRad = yawRad; state.pitchRad = pitchRad; state.dolly = dolly;
        dirty = true;
      },
    };

    requestAnimationFrame(tick);
  } catch (err) {
    console.error(err);
    $("gpuLed").className = "gpu-led err";
    $("gpuText").textContent = "WebGL2 unavailable";
    showLoading("Initialization Error", err.message, 0);
  }
}

boot();
