// Zero-allocation 16-bit counting sort + arsinh-CoC depth-slab stratification.
// Sorts visible Gaussians strictly front-to-back (ascending z_cam > 0.05) and partitions them
// into L contiguous depth slabs with opacity-weighted harmonic mean `slabInvZmm[l]`.

const BUCKETS = 65536;

export class DepthSlabSorter {
  constructor() {
    this.capacity = 0;
    this.counts = new Int32Array(BUCKETS);
    this.starts = new Int32Array(BUCKETS);
    this.zBuf = null;
    this.keyBuf = null;
    this.visIdx = null;
    this.sortedIdx = null;
    this.slabStart = new Int32Array(32);
    this.slabCount = new Int32Array(32);
    this.slabInvZmm = new Float32Array(32);
  }

  ensureCapacity(n) {
    if (n <= this.capacity) return;
    this.capacity = n;
    this.zBuf = new Float32Array(n);
    this.keyBuf = new Uint16Array(n);
    this.visIdx = new Int32Array(n);
    this.sortedIdx = new Int32Array(n);
  }

  sortAndStratify(xyz, count, viewMat, L, focusDepth, sceneToMm, fRefPx, focalMm, fNumber, arsinhSigma = 6.0) {
    this.ensureCapacity(count);
    const counts = this.counts;
    const starts = this.starts;
    const zBuf = this.zBuf;
    const keyBuf = this.keyBuf;
    const visIdx = this.visIdx;
    const sortedIdx = this.sortedIdx;

    // Camera forward row (row 2 of row-major OpenCV viewMat)
    const r20 = viewMat[8], r21 = viewMat[9], r22 = viewMat[10], t2 = viewMat[11];

    let zMin = 1e20;
    let zMax = -1e20;
    let nVis = 0;

    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      const z = r20 * xyz[i3 + 0] + r21 * xyz[i3 + 1] + r22 * xyz[i3 + 2] + t2;
      if (z > 0.05) {
        zBuf[nVis] = z;
        visIdx[nVis] = i;
        if (z < zMin) zMin = z;
        if (z > zMax) zMax = z;
        nVis++;
      }
    }

    if (nVis === 0) {
      for (let l = 0; l < L; l++) {
        this.slabStart[l] = 0;
        this.slabCount[l] = 0;
        this.slabInvZmm[l] = 1.0 / Math.max(focusDepth * sceneToMm, 50.0);
      }
      return 0;
    }

    // 16-bit log-depth key: uniform relative depth precision across [zMin, zMax] front-to-back!
    const logZMin = Math.log(Math.max(zMin, 0.05));
    const logZMax = Math.log(Math.max(zMax, zMin + 1e-4));
    const logSpan = (BUCKETS - 1) / Math.max(logZMax - logZMin, 1e-6);

    counts.fill(0);
    for (let k = 0; k < nVis; k++) {
      let b = Math.round((Math.log(zBuf[k]) - logZMin) * logSpan);
      if (b < 0) b = 0;
      else if (b >= BUCKETS) b = BUCKETS - 1;
      keyBuf[k] = b;
      counts[b]++;
    }

    let acc = 0;
    for (let b = 0; b < BUCKETS; b++) {
      starts[b] = acc;
      acc += counts[b];
    }

    for (let k = 0; k < nVis; k++) {
      const pos = starts[keyBuf[k]]++;
      sortedIdx[pos] = visIdx[k];
    }

    // Partition front-to-back sorted Gaussians into L contiguous arsinh-CoC slabs
    const invZf = 1.0 / Math.max(focusDepth, 0.05);
    const AMm = focalMm / (2.0 * Math.max(fNumber, 0.5));
    const cocScale = fRefPx * (AMm / Math.max(sceneToMm, 1e-3));
    const invSig = 1.0 / Math.max(arsinhSigma, 1e-3);
    const cocClip = 128.0;

    // Sample robust CoC range from the sorted front-to-back distribution (0.2% .. 99.8%)
    const getZAt = (sIdx) => {
      const g = sortedIdx[Math.max(0, Math.min(nVis - 1, sIdx))];
      const g3 = g * 3;
      return Math.max(0.05, r20 * xyz[g3 + 0] + r21 * xyz[g3 + 1] + r22 * xyz[g3 + 2] + t2);
    };

    const zLoQ = getZAt(Math.floor(nVis * 0.002));
    const zHiQ = getZAt(Math.floor(nVis * 0.998));
    const clampCoc = (z) => Math.max(-cocClip, Math.min(cocClip, cocScale * (invZf - 1.0 / z)));
    const cLo = clampCoc(zLoQ);
    const cHi = Math.max(cLo + 1e-3, clampCoc(zHiQ));

    const pLo = Math.asinh(cLo * invSig);
    const pHi = Math.max(pLo + 1e-4, Math.asinh(cHi * invSig));
    const dPsi = (pHi - pLo) / Math.max(L, 1);
    let pStart = pLo;
    if (cLo < 0.0 && cHi > 0.0 && L > 1) {
      let lf = Math.floor(-pLo / Math.max(dPsi, 1e-6) + 0.5);
      lf = Math.max(0, Math.min(L - 1, lf));
      pStart = -(lf + 0.5) * dPsi;
    }

    // Binary search each slab boundary directly inside the sorted front-to-back array!
    const invS2Mm = 1.0 / Math.max(sceneToMm, 1e-3);
    const defaultInvZmm = 1.0 / Math.max(focusDepth * sceneToMm, 50.0);

    let prevBound = 0;
    for (let l = 0; l < L; l++) {
      let nextBound = nVis;
      if (l < L - 1) {
        const pEdge = pStart + (l + 1) * dPsi;
        const cEdge = Math.sinh(pEdge) / invSig;
        // Convert CoC edge back to z threshold (if valid)
        const invZEdge = invZf - cEdge / Math.max(cocScale, 1e-6);
        if (invZEdge <= 1e-5) {
          nextBound = nVis;
        } else {
          const zEdge = 1.0 / invZEdge;
          let lo = prevBound;
          let hi = nVis;
          while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            const g3 = sortedIdx[mid] * 3;
            const zm = r20 * xyz[g3 + 0] + r21 * xyz[g3 + 1] + r22 * xyz[g3 + 2] + t2;
            if (zm < zEdge) lo = mid + 1;
            else hi = mid;
          }
          nextBound = lo;
        }
      }

      const cnt = Math.max(0, nextBound - prevBound);
      this.slabStart[l] = prevBound;
      this.slabCount[l] = cnt;

      if (cnt > 0) {
        // Fast representative harmonic mean inv_z_mm from strided samples inside slab
        const stride = Math.max(1, Math.floor(cnt / 64));
        let sumInvZ = 0.0;
        let nS = 0;
        for (let k = prevBound; k < nextBound; k += stride) {
          const g3 = sortedIdx[k] * 3;
          const zk = Math.max(0.05, r20 * xyz[g3 + 0] + r21 * xyz[g3 + 1] + r22 * xyz[g3 + 2] + t2);
          sumInvZ += 1.0 / zk;
          nS++;
        }
        this.slabInvZmm[l] = (sumInvZ / Math.max(nS, 1)) * invS2Mm;
      } else {
        this.slabInvZmm[l] = defaultInvZmm;
      }
      prevBound = nextBound;
    }

    return nVis;
  }
}
