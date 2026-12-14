// Author: Pranjal Singh Sesodia
// pose.js - whole-body joints with RTMW-x (rtmlib's preprocessing and SimCC decoding), the box
// growth of pose_rtmw, the mapping onto 33 MediaPipe-style joints, temporal_check and smooth_kps.
// Arrays the Python keeps in float32 are rounded the same way here (fround).

import { run } from './runtime.js';
import { LSH, RSH, LHP, RHP, LPI, LIN, LTH, RPI, RIN, RTH, affineFrom3, warpAffine8UC3 } from './util.js';

const f = Math.fround;
const MEAN = [123.675, 116.28, 103.53], STD = [58.395, 57.12, 57.375];
const IW = 288, IH = 384;

// rtmlib RTMPose: bbox_xyxy2cs(padding 1.25) -> top_down_affine -> normalise -> SimCC argmax.
// frame: {bgr (Uint8Array W*H*3), W, H}
export async function rtmw(frame, bbox) {
  const [x1, y1, x2, y2] = bbox;
  const cx = (x1 + x2) * 0.5, cy = (y1 + y2) * 0.5;
  let bw = (x2 - x1) * 1.25, bh = (y2 - y1) * 1.25;
  const ar = IW / IH;
  if (bw > bh * ar) bh = bw / ar; else bw = bh * ar;
  // get_warp_matrix(center, scale, 0, (288, 384)): three point pairs in float32 -> cv2.getAffineTransform
  const s0 = [f(cx), f(cy)], s1 = [f(cx + 0), f(cy + bw * -0.5)];
  const dir = [f(s0[0] - s1[0]), f(s0[1] - s1[1])], s2 = [f(s1[0] - dir[1]), f(s1[1] + dir[0])];
  const M = affineFrom3([s0, s1, s2], [[144, 192], [144, 48], [0, 48]]);
  const d = warpAffine8UC3(frame.bgr, frame.W, frame.H, M, IW, IH);
  const P = IW * IH, inp = new Float32Array(3 * P);
  for (let p = 0; p < P; p++) for (let c = 0; c < 3; c++) inp[c * P + p] = (d[p * 3 + c] - MEAN[c]) / STD[c];
  const out = await run('rtmw', { input: { data: inp, dims: [1, 3, IH, IW] } });
  const sx = out.simcc_x.data, sy = out.simcc_y.data, K = out.simcc_x.dims[1], WX = out.simcc_x.dims[2], WY = out.simcc_y.dims[2];
  const kk = new Float64Array(K * 2), ss = new Float32Array(K);
  for (let k = 0; k < K; k++) {
    let ax = 0, mx = sx[k * WX], ay = 0, my = sy[k * WY];
    for (let q = 1; q < WX; q++) if (sx[k * WX + q] > mx) { mx = sx[k * WX + q]; ax = q; }
    for (let q = 1; q < WY; q++) if (sy[k * WY + q] > my) { my = sy[k * WY + q]; ay = q; }
    const v = f(0.5 * f(mx + my)); ss[k] = v;
    let lx = ax, ly = ay; if (v <= 0) { lx = -1; ly = -1; }
    kk[k * 2] = (f(lx / 2) / IW) * bw + cx - bw / 2;
    kk[k * 2 + 1] = (f(ly / 2) / IH) * bh + cy - bh / 2;
  }
  return { kk, ss };
}

const goodMask = (ss) => Array.from(ss, (s, k) => (s > 2.5 && k < 23) || (s > 3.0 && k >= 91));

// pose_rtmw for one frame: the crop grows while confident joints touch its edge
export async function poseFrame(frame, box) {
  const W = frame.W, H = frame.H;
  let b = box.slice(), kk, ss;
  for (let it = 0; it < 3; it++) {
    ({ kk, ss } = await rtmw(frame, b));
    const good = goodMask(ss); if (good.filter(Boolean).length < 4) break;
    let kb = [Infinity, Infinity, -Infinity, -Infinity];
    good.forEach((g, k) => { if (!g) return; const x = kk[2 * k], y = kk[2 * k + 1]; kb = [Math.min(kb[0], x), Math.min(kb[1], y), Math.max(kb[2], x), Math.max(kb[3], y)]; });
    const w = b[2] - b[0], h = b[3] - b[1];
    const near = kb[0] < b[0] + 0.06 * w || kb[1] < b[1] + 0.06 * h || kb[2] > b[2] - 0.06 * w || kb[3] > b[3] - 0.06 * h;
    if (!near) break;
    const m = 0.12 * Math.max(w, h), lim = [W, H, W, H];
    const nb = [Math.min(b[0], kb[0] - m), Math.min(b[1], kb[1] - m), Math.max(b[2], kb[2] + m), Math.max(b[3], kb[3] + m)].map((v, k) => Math.min(Math.max(v, 0), lim[k]));
    if (nb.every((v, k) => Math.abs(v - b[k]) <= 4 + 1e-5 * Math.abs(b[k]))) break;
    b = nb;
  }
  const wb = new Float32Array(133 * 3);
  for (let k = 0; k < 133; k++) { wb[3 * k] = kk[2 * k]; wb[3 * k + 1] = kk[2 * k + 1]; wb[3 * k + 2] = ss[k]; }
  const good = goodMask(ss); let ext;
  if (good.some(Boolean)) {
    let e = [box[0], box[1], box[2], box[3]];
    good.forEach((g, k) => { if (!g) return; const x = kk[2 * k], y = kk[2 * k + 1]; e = [Math.min(e[0], x), Math.min(e[1], y), Math.max(e[2], x), Math.max(e[3], y)]; });
    ext = Float32Array.from(e);
  } else ext = Float32Array.from(box);
  return { wb, ext };
}

// ------------------------------------------------------------ 133 whole-body joints -> 33
const COCO2MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
const WB_TO_MP = new Map([...COCO2MP.map((m, c) => [c, m]),
  [91 + 17, LPI], [91 + 5, LIN], [91 + 2, LTH], [112 + 17, RPI], [112 + 5, RIN], [112 + 2, RTH], [19, 29], [17, 31], [22, 30], [20, 32]]);
const NANP = () => { const a = new Float32Array(99); a.fill(NaN); return a; };
// wbs: Map frame -> Float32Array(399); returns array (per frame) of Float32Array(33*3) or null
export function rtmwToMp(wbs, n) {
  const A = Array.from({ length: n }, () => NANP());
  for (const [i, wb] of wbs) {
    if (!Number.isFinite(wb[0])) continue;
    for (const [c, m] of WB_TO_MP) {
      A[i][3 * m] = wb[3 * c]; A[i][3 * m + 1] = wb[3 * c + 1];
      const v = f(f(wb[3 * c + 2] - 1) / 3); A[i][3 * m + 2] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
  }
  return A;
}

const fin = (P, j) => Number.isFinite(P[3 * j]);
function norm32(dx, dy) { return f(Math.sqrt(f(f(dx * dx) + f(dy * dy)))); }
export function bodyScale32(P) {
  const sw = norm32(f(P[3 * LSH] - P[3 * RSH]), f(P[3 * LSH + 1] - P[3 * RSH + 1]));
  const mx = f(f(f(P[3 * LSH] + P[3 * RSH]) / 2) - f(f(P[3 * LHP] + P[3 * RHP]) / 2));
  const my = f(f(f(P[3 * LSH + 1] + P[3 * RSH + 1]) / 2) - f(f(P[3 * LHP + 1] + P[3 * RHP + 1]) / 2));
  const tl = norm32(mx, my), t2 = f(f(0.62) * tl);
  // Python max(sw, 0.62*tl, 1.0): the first of equal values wins (matters only for the type)
  let m = sw; if (t2 > m) m = t2; if (1.0 > m) m = 1.0;
  return m;
}
function median32(v) { const a = Float32Array.from(v).sort(), n = a.length; return n % 2 ? a[(n - 1) / 2] : f(f(a[n / 2 - 1] + a[n / 2]) / 2); }

export function temporalCheck(Kin, shot, have, maxJump = 0.35) {
  const K = Kin.map((P) => Float32Array.from(P)), n = K.length;
  for (let i = 0; i < n; i++) {
    if (!have[i]) continue;
    const P = K[i];
    if (![LSH, RSH, LHP, RHP].every((j) => fin(P, j))) continue;
    const S = bodyScale32(P);
    const nb = [i - 2, i - 1, i + 1, i + 2].filter((j) => j >= 0 && j < n && shot[j] === shot[i] && have[j]);
    if (nb.length < 2) continue;
    const Q = nb.map((j) => Float32Array.from(K[j]));
    for (let j = 0; j < 33; j++) {
      const q = Q.filter((R) => Number.isFinite(R[3 * j]) && R[3 * j + 2] > 0.4);
      if (q.length < 2 || !fin(P, j)) continue;
      const mx = median32(q.map((R) => R[3 * j])), my = median32(q.map((R) => R[3 * j + 1])), mv = median32(q.map((R) => R[3 * j + 2]));
      if (norm32(f(P[3 * j] - mx), f(P[3 * j + 1] - my)) > f(f(maxJump) * S) && P[3 * j + 2] < mv) {
        K[i][3 * j] = mx; K[i][3 * j + 1] = my; K[i][3 * j + 2] = f(mv * 0.8);
      }
    }
  }
  return K;
}

export function smoothKps(kps, shot, sigma = 1.6) {
  const out = kps.map((P) => Float32Array.from(P));
  const r = Math.trunc(3 * sigma), g = []; for (let k = -r; k <= r; k++) g.push(Math.exp(-0.5 * (k / sigma) ** 2));
  const conv = (x) => { // np.convolve(x, g, 'same')
    const n = x.length, m = g.length, L = Math.max(n, m), off = Math.floor((n + m - 1 - L) / 2), o = new Float64Array(L);
    for (let t = 0; t < L; t++) { const q = t + off; let s = 0; for (let j = 0; j < m; j++) { const i = q - j; if (i >= 0 && i < n) s += x[i] * g[j]; } o[t] = s; }
    return o;
  };
  for (const s of [...new Set(shot)]) {
    const idx = []; shot.forEach((v, i) => { if (v === s) idx.push(i); });
    for (let j = 0; j < 33; j++) {
      const w = idx.map((i) => { const P = kps[i], v = P[3 * j + 2]; return Number.isFinite(P[3 * j]) ? (Number.isNaN(v) ? 0 : v) : 0; });
      const den = conv(w);
      for (let c = 0; c < 2; c++) {
        const num = conv(idx.map((i, k) => { const v = kps[i][3 * j + c]; return f((Number.isNaN(v) ? 0 : v) * w[k]); }));
        idx.forEach((i, k) => { out[i][3 * j + c] = den[k] > 0.15 ? f(num[k] / Math.max(den[k], 1e-6)) : NaN; });
      }
    }
  }
  return out;
}
