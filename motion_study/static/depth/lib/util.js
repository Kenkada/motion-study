// Author: Pranjal Singh Sesodia
// util.js - numeric helpers that behave exactly like the Python/NumPy calls in figure_sketch.py
// (rounding rules, np.convolve 'same', np.percentile, np.median, linear_sum_assignment ...).

export const NOSE = 0, LEAR = 7, REAR = 8;
export const LSH = 11, RSH = 12, LEL = 13, REL = 14, LWR = 15, RWR = 16;
export const LPI = 17, RPI = 18, LIN = 19, RIN = 20, LTH = 21, RTH = 22;
export const LHP = 23, RHP = 24;

// Python round() / np.round: halves go to the even neighbour
export function rnd(x) {
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1; if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}
export const trunc = Math.trunc;            // int(x), .astype(np.int32)
export const isF = Number.isFinite;

export function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
  return ix * iy / Math.max(u, 1e-6);
}
export function inside(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return ix * iy / Math.max((a[2] - a[0]) * (a[3] - a[1]), 1e-6);
}

// P: array of 33 [x, y, vis] (NaN when unknown)
export function bodyScale(P) {
  const sw = Math.hypot(P[LSH][0] - P[RSH][0], P[LSH][1] - P[RSH][1]);
  const tl = Math.hypot((P[LSH][0] + P[RSH][0]) / 2 - (P[LHP][0] + P[RHP][0]) / 2, (P[LSH][1] + P[RSH][1]) / 2 - (P[LHP][1] + P[RHP][1]) / 2);
  return Math.max(sw, 0.62 * tl, 1.0);
}
export const visOk = (P, ids, thr = 0.35) => ids.every((i) => isF(P[i][0]) && P[i][2] >= thr);
export const finiteJ = (P, ids) => ids.every((i) => isF(P[i][0]));

export function median(arr) {
  const a = Float64Array.from(arr).sort(), n = a.length;
  if (!n) return NaN;
  return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
}
// np.percentile, default 'linear' method
export function percentileSorted(a, q) {
  const pos = (a.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.min(a.length - 1, lo + 1);
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}

// np.convolve(x, g, 'same') for len(x) >= 1, odd len(g)
export function convolveSame(x, g) {
  const n = x.length, m = g.length, full = new Float64Array(n + m - 1);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) full[i + j] += x[i] * g[j];
  const L = Math.max(n, m), off = Math.floor((n + m - 1 - L) / 2), out = new Float64Array(L);
  for (let i = 0; i < L; i++) out[i] = full[i + off];
  return out;
}

export function linspace(a, b, n) { const o = []; for (let k = 0; k < n; k++) o.push(n === 1 ? a : a + (b - a) * k / (n - 1)); return o; }

// scipy.optimize.linear_sum_assignment (minimum cost) for a rectangular matrix C[r][c].
// Hungarian algorithm (Jonker-Volgenant style shortest augmenting paths) on the transposed
// problem when there are more rows than columns. Returns [rows, cols], rows ascending.
export function linearSumAssignment(C) {
  const nr = C.length, nc = nr ? C[0].length : 0;
  if (!nr || !nc) return [[], []];
  const tr = nr > nc, n = tr ? nc : nr, m = tr ? nr : nc;
  const a = (i, j) => (tr ? C[j][i] : C[i][j]);
  const u = new Float64Array(n + 1), v = new Float64Array(m + 1), p = new Int32Array(m + 1), way = new Int32Array(m + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i; let j0 = 0; const minv = new Float64Array(m + 1).fill(Infinity), used = new Uint8Array(m + 1);
    do {
      used[j0] = 1; const i0 = p[j0]; let delta = Infinity, j1 = 0;
      for (let j = 1; j <= m; j++) if (!used[j]) {
        const cur = a(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j++) if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const pairs = [];
  for (let j = 1; j <= m; j++) if (p[j]) pairs.push(tr ? [j - 1, p[j] - 1] : [p[j] - 1, j - 1]);
  pairs.sort((x, y) => x[0] - y[0]);
  return [pairs.map((q) => q[0]), pairs.map((q) => q[1])];
}

// cv::getAffineTransform: the 6x6 system solved with OpenCV's LU (partial pivoting), in doubles.
// (OpenCV.js's binding returns a less precise matrix, which shifts warped pixels.)
export function affineFrom3(src, dst) {
  const A = new Float64Array(36), b = new Float64Array(6);
  for (let i = 0; i < 3; i++) {
    const j = i * 12, k = i * 12 + 6;
    A[j] = A[k + 3] = src[i][0]; A[j + 1] = A[k + 4] = src[i][1]; A[j + 2] = A[k + 5] = 1;
    b[i * 2] = dst[i][0]; b[i * 2 + 1] = dst[i][1];
  }
  const m = 6;
  for (let i = 0; i < m; i++) {
    let k = i;
    for (let j = i + 1; j < m; j++) if (Math.abs(A[j * m + i]) > Math.abs(A[k * m + i])) k = j;
    if (k !== i) { for (let j = i; j < m; j++) { const t = A[i * m + j]; A[i * m + j] = A[k * m + j]; A[k * m + j] = t; } const t = b[i]; b[i] = b[k]; b[k] = t; }
    const d = -1 / A[i * m + i];
    for (let j = i + 1; j < m; j++) {
      const alpha = A[j * m + i] * d;
      for (let q = i + 1; q < m; q++) A[j * m + q] += alpha * A[i * m + q];
      b[j] += alpha * b[i];
    }
  }
  for (let i = m - 1; i >= 0; i--) { let s = b[i]; for (let q = i + 1; q < m; q++) s -= A[i * m + q] * b[q]; b[i] = s / A[i * m + i]; }
  return Array.from(b);
}

// cv::warpAffine(INTER_LINEAR, BORDER_CONSTANT 0) on 8-bit 3-channel images, following OpenCV 5's
// SIMD kernel (what the desktop version runs): float32 coordinates from one fused multiply-add,
// two fused-multiply-add interpolation steps, round half to even. src: Uint8Array W*H*3.
// (A float32 multiply-add of these magnitudes is exact in double, so fround(a*b+c) is the FMA.)
export function warpAffine8UC3(src, W, H, dM, ow, oh) {
  // without WARP_INVERSE_MAP, OpenCV first inverts the matrix (in doubles)
  const m = dM.slice(); let D = m[0] * m[4] - m[1] * m[3]; D = D !== 0 ? 1 / D : 0;
  const A11 = m[4] * D, A22 = m[0] * D; m[0] = A11; m[1] *= -D; m[3] *= -D; m[4] = A22;
  const b1 = -m[0] * m[2] - m[1] * m[5], b2 = -m[3] * m[2] - m[4] * m[5]; m[2] = b1; m[5] = b2;
  const f = Math.fround, M = m.map(f), out = new Uint8Array(ow * oh * 3);
  const px = (x, y, c) => (x >= 0 && y >= 0 && x < W && y < H ? src[(y * W + x) * 3 + c] : 0);
  for (let y = 0; y < oh; y++) {
    const Mx = f(f(y * M[1]) + M[2]), My = f(f(y * M[4]) + M[5]);
    for (let x = 0; x < ow; x++) {
      const sx = f(M[0] * x + Mx), sy = f(M[3] * x + My);
      const ix = Math.floor(sx), iy = Math.floor(sy), ax = f(sx - ix), ay = f(sy - iy);
      const inner = ix >= 0 && iy >= 0 && ix < W - 1 && iy < H - 1;
      for (let c = 0; c < 3; c++) {
        let p00, p01, p10, p11;
        if (inner) { const o = (iy * W + ix) * 3 + c; p00 = src[o]; p01 = src[o + 3]; p10 = src[o + W * 3]; p11 = src[o + W * 3 + 3]; }
        else { p00 = px(ix, iy, c); p01 = px(ix + 1, iy, c); p10 = px(ix, iy + 1, c); p11 = px(ix + 1, iy + 1, c); }
        const v0 = f(ax * (p01 - p00) + p00), v1 = f(ax * (p11 - p10) + p10), v = f(ay * f(v1 - v0) + v0);
        out[(y * ow + x) * 3 + c] = v <= 0 ? 0 : v >= 255 ? 255 : rnd(v);
      }
    }
  }
  return out;
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const tick = () => new Promise((r) => setTimeout(r, 0));
