// Exact JavaScript port of OpenLensGS Hamilton-Seidel PolyLens model & FastPolyLens-v3 LUT builder.
// Mirrors `openlens_gs/lenses/polylens_model.py` and `openlens_gs/cuda/fast_polylens_cuda.py` Kernel 1.

export const LENS_CATALOG = [
  {
    id: "canon_ef50_f18",
    name: "Canon EF 50mm f/1.8",
    short: "EF 50 f/1.8",
    category: "Prescription-Fitted",
    mount: "Double-Gauss",
    focal_mm: 50.0,
    min_f: 1.8,
    max_f: 16.0,
    default_f: 1.8,
    default_blades: 7,
    tag: "Prescription",
    accent: "#60a5fa",
    desc: "Patent prescription 6-element Double-Gauss prime with neutral circular highlights and mild mechanical cat's-eye corners.",
  },
  {
    id: "canon_50mm_f14_raw_cal",
    name: "Canon EF 50mm f/1.2L @ f/2.5 (RAW-Cal)",
    short: "50 f/2.5 RAW-Cal",
    category: "Empirical Calibrated",
    mount: "5th-Order Cal.",
    focal_mm: 50.0,
    min_f: 2.5,
    max_f: 16.0,
    default_f: 2.5,
    default_blades: 0,
    tag: "Empirical RAW",
    accent: "#f59e0b",
    desc: "5th-order polynomial profile empirically calibrated on a Canon EOS 6D Mark II + EF 50mm f/1.2L @ f/2.5 CR2 RAW focal stack.",
  },
  {
    id: "canon_ef85_f18",
    name: "Canon EF 85mm f/1.8 USM",
    short: "EF 85 Portrait",
    category: "Prescription-Fitted",
    mount: "Portrait Tele",
    focal_mm: 85.0,
    min_f: 1.8,
    max_f: 16.0,
    default_f: 1.8,
    default_blades: 0,
    tag: "Prescription",
    accent: "#a78bfa",
    desc: "Prescription-fitted portrait telephoto with creamy subject separation and natural off-axis cat's-eye vignetting.",
  },
  {
    id: "petzval_85_swirly",
    name: "Petzval-Style 85mm f/1.8",
    short: "Petzval Swirl",
    category: "Stylized Physical Simulation",
    mount: "Stylized Petzval",
    focal_mm: 85.0,
    min_f: 1.8,
    max_f: 16.0,
    default_f: 1.8,
    default_blades: 0,
    tag: "Stylized Sim",
    accent: "#fb923c",
    desc: "Synthetic 1840-style 4-element Petzval doublet simulation with strong field curvature and tangential swirly vortex bokeh.",
  },
  {
    id: "trioplan_100_bubble",
    name: "Trioplan-Style 100mm f/2.8",
    short: "Trioplan Bubble",
    category: "Stylized Physical Simulation",
    mount: "Stylized Triplet",
    focal_mm: 100.0,
    min_f: 2.8,
    max_f: 16.0,
    default_f: 2.8,
    default_blades: 0,
    tag: "Stylized Sim",
    accent: "#34d399",
    desc: "Stylized triplet with over-corrected 3rd-order spherical aberration creating crisp bright soap-bubble bokeh rims.",
  },
  {
    id: "cooke_anamorphic_2x",
    name: "Cooke-Style 2× Anamorphic 50mm",
    short: "Anamorphic 2×",
    category: "Stylized Physical Simulation",
    mount: "Stylized 2× Cine",
    focal_mm: 50.0,
    min_f: 1.6,
    max_f: 16.0,
    default_f: 2.0,
    default_blades: 0,
    tag: "Stylized 2×",
    accent: "#38bdf8",
    desc: "Focus-compensated 2:1 horizontal pupil squeeze (tall oval bokeh) paired with subtle horizontal cinema blue highlight streak.",
  },
  {
    id: "canon_rf35_f18_macro",
    name: "RF 35mm-Style f/1.8 Macro",
    short: "35mm Macro Sim",
    category: "Stylized Physical Simulation",
    mount: "Wide Macro",
    focal_mm: 35.0,
    min_f: 1.8,
    max_f: 16.0,
    default_f: 1.8,
    default_blades: 9,
    tag: "Stylized Sim",
    accent: "#f472b6",
    desc: "Wide close-focus prescription scaled to f/1.8 with pronounced foreground bokeh and axial longitudinal chromatic aberration.",
  },
  {
    id: "canon_ef100_f28_macro",
    name: "Canon EF 100mm f/2.8 Macro",
    short: "EF 100 Macro",
    category: "Prescription-Fitted",
    mount: "Tele Macro",
    focal_mm: 100.0,
    min_f: 2.8,
    max_f: 16.0,
    default_f: 2.8,
    default_blades: 9,
    tag: "Prescription",
    accent: "#2dd4bf",
    desc: "Flat-field telephoto macro prescription delivering compressed background perspective and razor-clean micro-contrast.",
  },
];

export const LENS_BY_ID = Object.fromEntries(LENS_CATALOG.map((c) => [c.id, c]));

export function buildParityExponents(degree = 5) {
  const evenExps = [];
  const oddExps = [];
  for (let total = 1; total <= degree; total += 2) {
    for (let pr = 0; pr <= total; pr++) {
      for (let pu = 0; pu <= total - pr; pu++) {
        const pv = total - pr - pu;
        if (pv % 2 === 0) evenExps.push([pr, pu, pv]);
        else oddExps.push([pr, pu, pv]);
      }
    }
  }
  return { evenExps, oddExps };
}

function buildVogelBank(S, KRot, stopScale) {
  // Single unified N_tot = S * KRot golden-angle blue-noise Vogel disk interleaved
  // across KRot progressive banks (stride = KRot). Eliminates concentric ring banding
  // so progressive accumulation converges smoothly to an exact N_tot-sample disk.
  const nTot = S * KRot;
  const uv = new Float32Array(nTot * 2);
  const goldenAngle = Math.PI * (3.0 - Math.sqrt(5.0));
  for (let rot = 0; rot < KRot; rot++) {
    for (let i = 0; i < S; i++) {
      const sampleIdx = i * KRot + rot;
      const r = Math.sqrt((sampleIdx + 0.5) / nTot) * stopScale;
      const ang = sampleIdx * goldenAngle;
      const idx = (rot * S + i) * 2;
      uv[idx + 0] = r * Math.cos(ang);
      uv[idx + 1] = r * Math.sin(ang);
    }
  }
  return uv;
}

export class LensLibrary {
  constructor() {
    this.profiles = {};
    this.lutCache = new Map();
  }

  async load(url = "./data/fitted_presets.json") {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to load optical presets (${resp.status})`);
    }
    const raw = await resp.json();
    for (const [id, d] of Object.entries(raw)) {
      const degree = d.degree | 0;
      const { evenExps, oddExps } = buildParityExponents(degree);
      let maxDeg = 1;
      for (const e of evenExps) maxDeg = Math.max(maxDeg, e[0] + e[1] + e[2]);
      for (const e of oddExps) maxDeg = Math.max(maxDeg, e[0] + e[1] + e[2]);
      this.profiles[id] = {
        lens_id: d.lens_id,
        display_name: d.display_name,
        degree,
        efl_mm: d.efl_mm,
        f_number_native: d.f_number_native,
        r_max_mm: d.r_max_mm,
        focus_mm_ref: d.focus_mm_ref,
        anamorphic_squeeze: d.anamorphic_squeeze ?? 1.0,
        anamorphic_flare: d.anamorphic_flare ?? 0.0,
        breathing_coeff: d.breathing_coeff ?? 0.06,
        bubble_ring_boost: d.bubble_ring_boost ?? 0.0,
        c_pf_par: d.c_pf_par,
        c_o_par_mm: d.c_o_par_mm,
        c_pf_perp: d.c_pf_perp,
        c_o_perp_mm: d.c_o_perp_mm,
        barrel_params: d.barrel_params,
        evenExps,
        oddExps,
        maxDeg,
      };
    }
  }

  getProfile(lensId) {
    const p = this.profiles[lensId];
    if (!p) throw new Error(`Unknown lens profile: ${lensId}`);
    return p;
  }

  exportBuffers(lensId, focusMm, focalMm, fNumber, focusBreathing = true) {
    const p = this.getProfile(lensId);
    const zf = Math.max(focusMm ?? p.focus_mm_ref, 50.0);
    const effEfl = focalMm ?? p.efl_mm;
    const effFnum = fNumber ?? p.f_number_native;

    const zoomRatio = p.efl_mm / Math.max(effEfl, 5.0);
    const breath = 1.0 + (focusBreathing ? p.breathing_coeff * (effEfl / Math.max(zf, 150.0)) : 0.0);
    const slopeScale = zoomRatio * breath;

    let stopScale = 1.0;
    let oGain = 1.0;
    if (effFnum >= p.f_number_native) {
      stopScale = p.f_number_native / Math.max(effFnum, 0.5);
      oGain = effEfl / p.efl_mm;
    } else {
      stopScale = 1.0;
      oGain = (effEfl / p.efl_mm) * (p.f_number_native / Math.max(effFnum, 0.5));
    }

    const oScale = oGain * zoomRatio;
    const invZf = 1.0 / zf;
    const Me = p.evenExps.length;
    const Mo = p.oddExps.length;

    const cTPar = [new Float32Array(Me), new Float32Array(Me), new Float32Array(Me)];
    const cOPar = [new Float32Array(Me), new Float32Array(Me), new Float32Array(Me)];
    const cTPerp = [new Float32Array(Mo), new Float32Array(Mo), new Float32Array(Mo)];
    const cOPerp = [new Float32Array(Mo), new Float32Array(Mo), new Float32Array(Mo)];

    for (let c = 0; c < 3; c++) {
      for (let m = 0; m < Me; m++) {
        const op = p.c_o_par_mm[c][m] * oScale;
        const pfp = p.c_pf_par[c][m] * slopeScale;
        cOPar[c][m] = op;
        cTPar[c][m] = pfp - op * invZf;
      }
      for (let m = 0; m < Mo; m++) {
        const ov = p.c_o_perp_mm[c][m] * oScale;
        const pfv = p.c_pf_perp[c][m] * slopeScale;
        cOPerp[c][m] = ov;
        cTPerp[c][m] = pfv - ov * invZf;
      }
    }

    const barrel = new Float32Array(15);
    for (let k = 0; k < 3; k++) {
      for (let j = 0; j < 5; j++) {
        barrel[k * 5 + j] = p.barrel_params[k][j];
      }
    }

    return {
      profile: p,
      cTPar,
      cOPar,
      cTPerp,
      cOPerp,
      barrel,
      rMaxMm: p.r_max_mm,
      eflMm: effEfl,
      fNumber: effFnum,
      stopScale,
      invZfMm: invZf,
      anamorphicSqueeze: p.anamorphic_squeeze,
      anamorphicFlare: p.anamorphic_flare,
      bubbleRingBoost: p.bubble_ring_boost,
      evenExps: p.evenExps,
      oddExps: p.oddExps,
      maxDeg: p.maxDeg,
    };
  }

  getOrBuildLUT(lensId, focusMm, focalMm, fNumber, S, KRot, irisBlades, irisRotDeg = 0.0, Nr = 64) {
    const key = [
      lensId,
      Math.round(focusMm * 10),
      Math.round(focalMm * 100),
      Math.round(fNumber * 1000),
      S,
      KRot,
      irisBlades,
      Nr,
    ].join("|");

    if (this.lutCache.has(key)) {
      return this.lutCache.get(key);
    }

    const bufs = this.exportBuffers(lensId, focusMm, focalMm, fNumber, true);
    const nTot = S * KRot;
    const uvAll = buildVogelBank(S, KRot, bufs.stopScale);
    const lutR = new Float32Array(Nr * nTot * 4);
    const lutG = new Float32Array(Nr * nTot * 4);
    const lutB = new Float32Array(Nr * nTot * 4);
    const lutDet = new Float32Array(Nr * nTot * 4);

    const { evenExps, oddExps, maxDeg, cTPar, cOPar, cTPerp, cOPerp, barrel } = bufs;
    const Me = evenExps.length;
    const Mo = oddExps.length;
    const rPow = new Float32Array(maxDeg + 1);
    const uPow = new Float32Array(maxDeg + 1);
    const vPow = new Float32Array(maxDeg + 1);
    rPow[0] = 1.0;
    uPow[0] = 1.0;
    vPow[0] = 1.0;

    // Precompute monomial integer arrays for fast loop
    const ePr = new Int32Array(Me), ePu = new Int32Array(Me), ePv = new Int32Array(Me);
    for (let m = 0; m < Me; m++) { ePr[m] = evenExps[m][0]; ePu[m] = evenExps[m][1]; ePv[m] = evenExps[m][2]; }
    const oPr = new Int32Array(Mo), oPu = new Int32Array(Mo), oPv = new Int32Array(Mo);
    for (let m = 0; m < Mo; m++) { oPr[m] = oddExps[m][0]; oPu[m] = oddExps[m][1]; oPv[m] = oddExps[m][2]; }

    // Precompute center survival count at rho = 0 for physical vignetting normalization
    const rk0 = Math.max(Math.abs(barrel[0]), 0.05);
    const rk02 = rk0 * rk0;
    const polySec = irisBlades >= 5 ? (2.0 * Math.PI) / irisBlades : 1.0;
    const polyApoth = irisBlades >= 5 ? bufs.stopScale * Math.cos(Math.PI / irisBlades) : 1.0;
    const irisRotRad = (irisRotDeg * Math.PI) / 180.0;
    let centerSurv = 0;
    for (let i = 0; i < S; i++) {
      const uk = uvAll[i * 2 + 0];
      const vk = uvAll[i * 2 + 1];
      const r2 = uk * uk + vk * vk;
      let ok = r2 <= rk02;
      if (ok) {
        const r1 = Math.max(Math.abs(barrel[5]), 0.05);
        const r2b = Math.max(Math.abs(barrel[10]), 0.05);
        if (r2 > r1 * r1 || r2 > r2b * r2b) ok = false;
      }
      if (ok && irisBlades >= 5) {
        const ang = Math.atan2(vk, uk) - irisRotRad;
        const am = ((ang + 2.0 * Math.PI + 0.5 * polySec) % polySec) - 0.5 * polySec;
        const rp = polyApoth / Math.max(Math.cos(am), 0.1);
        if (r2 > rp * rp) ok = false;
      }
      if (ok) centerSurv += 1;
    }
    centerSurv = Math.max(centerSurv, 1);

    let maxChromaMm = 0.0;
    for (let ri = 0; ri < Nr; ri++) {
      const rho = ri / Math.max(Nr - 1, 1);
      for (let p = 1; p <= maxDeg; p++) rPow[p] = rPow[p - 1] * rho;

      for (let s = 0; s < nTot; s++) {
        const uPar = uvAll[s * 2 + 0];
        const uPerp = uvAll[s * 2 + 1];
        for (let p = 1; p <= maxDeg; p++) {
          uPow[p] = uPow[p - 1] * uPar;
          vPow[p] = vPow[p - 1] * uPerp;
        }

        let tp0 = 0, tp1 = 0, tp2 = 0, op0 = 0, op1 = 0, op2 = 0;
        let tv0 = 0, tv1 = 0, tv2 = 0, ov0 = 0, ov1 = 0, ov2 = 0;
        let dtpDu = 0, dtpDv = 0, dopDu = 0, dopDv = 0;
        let dtvDu = 0, dtvDv = 0, dovDu = 0, dovDv = 0;

        for (let m = 0; m < Me; m++) {
          const pr = ePr[m], pu = ePu[m], pv = ePv[m];
          const rp = rPow[pr];
          const phi = rp * uPow[pu] * vPow[pv];
          tp0 += cTPar[0][m] * phi; op0 += cOPar[0][m] * phi;
          tp1 += cTPar[1][m] * phi; op1 += cOPar[1][m] * phi;
          tp2 += cTPar[2][m] * phi; op2 += cOPar[2][m] * phi;
          if (pu > 0) {
            const d = pu * rp * uPow[pu - 1] * vPow[pv];
            dtpDu += cTPar[1][m] * d;
            dopDu += cOPar[1][m] * d;
          }
          if (pv > 0) {
            const d = pv * rp * uPow[pu] * vPow[pv - 1];
            dtpDv += cTPar[1][m] * d;
            dopDv += cOPar[1][m] * d;
          }
        }

        for (let m = 0; m < Mo; m++) {
          const pr = oPr[m], pu = oPu[m], pv = oPv[m];
          const rp = rPow[pr];
          const phi = rp * uPow[pu] * vPow[pv];
          tv0 += cTPerp[0][m] * phi; ov0 += cOPerp[0][m] * phi;
          tv1 += cTPerp[1][m] * phi; ov1 += cOPerp[1][m] * phi;
          tv2 += cTPerp[2][m] * phi; ov2 += cOPerp[2][m] * phi;
          if (pu > 0) {
            const d = pu * rp * uPow[pu - 1] * vPow[pv];
            dtvDu += cTPerp[1][m] * d;
            dovDu += cOPerp[1][m] * d;
          }
          if (pv > 0) {
            const d = pv * rp * uPow[pu] * vPow[pv - 1];
            dtvDv += cTPerp[1][m] * d;
            dovDv += cOPerp[1][m] * d;
          }
        }

        const detA0 = dtpDu * dtvDv - dtpDv * dtvDu;
        const detA1 = (dtpDu * dovDv + dopDu * dtvDv) - (dtpDv * dovDu + dopDv * dtvDu);
        const detA2 = dopDu * dovDv - dopDv * dovDu;

        const outIdx = (ri * nTot + s) * 4;
        lutR[outIdx + 0] = tp0; lutR[outIdx + 1] = op0; lutR[outIdx + 2] = tv0; lutR[outIdx + 3] = ov0;
        lutG[outIdx + 0] = tp1; lutG[outIdx + 1] = op1; lutG[outIdx + 2] = tv1; lutG[outIdx + 3] = ov1;
        lutB[outIdx + 0] = tp2; lutB[outIdx + 1] = op2; lutB[outIdx + 2] = tv2; lutB[outIdx + 3] = ov2;
        lutDet[outIdx + 0] = detA0; lutDet[outIdx + 1] = detA1; lutDet[outIdx + 2] = detA2; lutDet[outIdx + 3] = 0.0;

        if (ri === Nr - 1 && s < S) {
          const dR = Math.abs(tp0 - tp1) + Math.abs(tv0 - tv1) + Math.abs(op0 - op1) * bufs.invZfMm + Math.abs(ov0 - ov1) * bufs.invZfMm;
          const dB = Math.abs(tp2 - tp1) + Math.abs(tv2 - tv1) + Math.abs(op2 - op1) * bufs.invZfMm + Math.abs(ov2 - ov1) * bufs.invZfMm;
          if (dR + dB > maxChromaMm) maxChromaMm = dR + dB;
        }
      }
    }

    const entry = {
      key,
      lensId,
      Nr,
      S,
      KRot,
      nTot,
      uvAll,
      lutR,
      lutG,
      lutB,
      lutDet,
      barrel,
      centerSurv,
      rMaxMm: bufs.rMaxMm,
      eflMm: bufs.eflMm,
      fNumber: bufs.fNumber,
      stopScale: bufs.stopScale,
      invZfMm: bufs.invZfMm,
      anamorphicSqueeze: bufs.anamorphicSqueeze,
      anamorphicFlare: bufs.anamorphicFlare,
      bubbleRingBoost: bufs.bubbleRingBoost,
      hasChroma: maxChromaMm > 5e-5,
      dirty: true,
    };

    if (this.lutCache.size > 16) {
      const oldest = this.lutCache.keys().next().value;
      this.lutCache.delete(oldest);
    }
    this.lutCache.set(key, entry);
    return entry;
  }
}
