// Author: Pranjal Singh Sesodia
// figure.js - from the exact SAM mask to the drawings: body_mask (occlusion bridging, specks, gaps),
// clean, the per-frame figure (cloud at 960 px), pick_frames, the shot window and draw_crisp
// (silhouette, line, cloud, depth, pair tiles), with the same OpenCV calls and float32 steps.
// Masks are Uint8Array 0/1 of W*H; P is a Float32Array of 33 joints x (x, y, visibility).

import { NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHP, RHP, rnd } from './util.js';
import { bodyScale32 } from './pose.js';
import { envelope, J, pt } from './geom.js';

const f = Math.fround;
const fin = Number.isFinite;

// ------------------------------------------------------------ small OpenCV helpers
export function toMat(cv, u8, H, W, type) {
  const M = new cv.Mat(H, W, type ?? cv.CV_8UC1); M.data.set(u8); return M;
}
const ellipse = (cv, k) => cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(k, k));
// Work only on the mask's bounding box plus a margin: morphology's default border never changes the
// result and the margin is all zeros, so the answer is the same as on the whole frame, only faster.
function bbox(u8, H, W) {
  let x0 = W, x1 = -1, y0 = H, y1 = -1;
  for (let y = 0; y < H; y++) { const o = y * W; let a = -1, b = -1; for (let x = 0; x < W; x++) if (u8[o + x]) { if (a < 0) a = x; b = x; } if (a >= 0) { if (y < y0) y0 = y; y1 = y; if (a < x0) x0 = a; if (b > x1) x1 = b; } }
  return x1 < 0 ? null : [x0, y0, x1, y1];
}
function onRoi(cv, u8, H, W, margin, fn) { // fn(roiMat) -> Mat of the same size (CV_8U or CV_32F)
  const b = bbox(u8, H, W);
  if (!b) return { out: new Uint8Array(H * W) }; // nothing set: closing, opening and blurring give nothing
  const x0 = Math.max(0, b[0] - margin), y0 = Math.max(0, b[1] - margin), x1 = Math.min(W - 1, b[2] + margin), y1 = Math.min(H - 1, b[3] + margin);
  const w = x1 - x0 + 1, h = y1 - y0 + 1, M = new cv.Mat(h, w, cv.CV_8UC1), md = M.data;
  for (let y = 0; y < h; y++) md.set(u8.subarray((y0 + y) * W + x0, (y0 + y) * W + x0 + w), y * w);
  const R = fn(M); M.delete();
  return { R, x0, y0, w, h };
}
// Dilation / erosion of a 0/1 mask by OpenCV's MORPH_ELLIPSE element, with per-row prefix sums
// (each element row is one run of columns). Same result as cv.morphologyEx with the default
// border (outside never dilates, never erodes), much faster than OpenCV.js for big elements.
const runsCache = new Map();
function ellipseRuns(cv, k) {
  if (runsCache.has(k)) return runsCache.get(k);
  const el = ellipse(cv, k), d = el.data, a = Math.floor(k / 2), runs = [];
  for (let i = 0; i < k; i++) {
    let lo = -1, hi = -1; for (let j = 0; j < k; j++) if (d[i * k + j]) { if (lo < 0) lo = j; hi = j; }
    if (lo >= 0) runs.push([i - a, lo - a, hi - a]); // row offset, column offsets lo..hi
  }
  el.delete(); runsCache.set(k, runs); return runs;
}
function dilateErode(src, h, w, runs, erode) {
  const pre = new Int32Array(h * (w + 1));
  for (let y = 0; y < h; y++) { let c = 0; const o = y * (w + 1); for (let x = 0; x < w; x++) { c += src[y * w + x]; pre[o + x + 1] = c; } }
  const out = new Uint8Array(h * w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = erode ? 1 : 0;
    for (let r = 0; r < runs.length; r++) {
      const yy = y + runs[r][0];
      if (yy < 0 || yy >= h) continue; // outside the image: neutral either way
      const a = x + runs[r][1], b = x + runs[r][2], ca = a < 0 ? 0 : a, cb = b >= w ? w - 1 : b, o = yy * (w + 1); // columns outside: neutral
      if (cb < ca) continue;
      const cnt = pre[o + cb + 1] - pre[o + ca];
      if (erode) { if (cnt < cb - ca + 1) { v = 0; break; } } else if (cnt > 0) { v = 1; break; }
    }
    out[y * w + x] = v;
  }
  return out;
}
function morph(cv, u8, H, W, op, k) {
  const runs = ellipseRuns(cv, k);
  const b = bbox(u8, H, W);
  if (!b) return new Uint8Array(H * W);
  const m = k + 2, x0 = Math.max(0, b[0] - m), y0 = Math.max(0, b[1] - m), x1 = Math.min(W - 1, b[2] + m), y1 = Math.min(H - 1, b[3] + m);
  const w = x1 - x0 + 1, h = y1 - y0 + 1, roi = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) roi.set(u8.subarray((y0 + y) * W + x0, (y0 + y) * W + x0 + w), y * w);
  // the ROI's own edges are image edges or all-zero margin: treat outside as neutral only at image
  // edges; inside the image the margin keeps every window's answer unchanged
  const r = op === cv.MORPH_CLOSE ? dilateErode(dilateErode(roi, h, w, runs, false), h, w, runs, true)
    : dilateErode(dilateErode(roi, h, w, runs, true), h, w, runs, false);
  const out = new Uint8Array(H * W);
  for (let y = 0; y < h; y++) out.set(r.subarray(y * w, (y + 1) * w), (y0 + y) * W + x0);
  return out;
}
// OpenCV.js reference, for tests
export function morphCV(cv, u8, H, W, op, k) {
  const M = toMat(cv, u8, H, W), O = new cv.Mat(), el = ellipse(cv, k);
  cv.morphologyEx(M, O, op, el, new cv.Point(-1, -1), 1, cv.BORDER_CONSTANT, cv.morphologyDefaultBorderValue());
  const out = Uint8Array.from(O.data); M.delete(); O.delete(); el.delete(); return out;
}
export const _morph = morph;
// connectedComponentsWithStats: labels (Int32Array) and areas per label
function components(cv, u8, H, W, conn) {
  const M = toMat(cv, u8, H, W), L = new cv.Mat(), St = new cv.Mat(), C = new cv.Mat();
  const n = cv.connectedComponentsWithStats(M, L, St, C, conn, cv.CV_32S);
  const lab = Int32Array.from(L.data32S), area = new Int32Array(n);
  for (let c = 0; c < n; c++) area[c] = St.data32S[c * 5 + 4];
  M.delete(); L.delete(); St.delete(); C.delete();
  return { n, lab, area };
}
function largest(area) { // 1 + argmax(area[1:]), the first one on ties
  let b = 1; for (let c = 2; c < area.length; c++) if (area[c] > area[b]) b = c; return b;
}
// findContours(RETR_EXTERNAL) and drawContours(-1, 1, filled)
function fillOuter(cv, u8, H, W) {
  const M = toMat(cv, u8, H, W), cs = new cv.MatVector(), hi = new cv.Mat();
  cv.findContours(M, cs, hi, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
  const O = cv.Mat.zeros(H, W, cv.CV_8UC1); cv.drawContours(O, cs, -1, new cv.Scalar(1), -1);
  const out = Uint8Array.from(O.data); M.delete(); cs.delete(); hi.delete(); O.delete(); return out;
}
// GaussianBlur(m as float32, (k, k), 0) > 0.5 (on the bounding box plus a zero margin: same result)
function blurThresh(cv, u8, H, W, k) {
  const out = new Uint8Array(H * W);
  const r = onRoi(cv, u8, H, W, k + 2, (M8) => { const M = new cv.Mat(); M8.convertTo(M, cv.CV_32F); const O = new cv.Mat(); cv.GaussianBlur(M, O, new cv.Size(k, k), 0, 0, cv.BORDER_DEFAULT); M.delete(); return O; });
  if (r.out) return out;
  const o = r.R.data32F;
  for (let y = 0; y < r.h; y++) for (let x = 0; x < r.w; x++) out[(r.y0 + y) * W + r.x0 + x] = o[y * r.w + x] > 0.5 ? 1 : 0;
  r.R.delete(); return out;
}
const sum = (m) => { let s = 0; for (let p = 0; p < m.length; p++) s += m[p]; return s; };
const odd = (x) => Math.trunc(x) | 1;

// clean(mask, S_px): largest component, holes filled, edge smoothed. k = max(3, int(S_px * 0.06) | 1)
export function clean(cv, mask, H, W, k) {
  const m = new Uint8Array(mask.length); for (let p = 0; p < m.length; p++) m[p] = mask[p] > 0 ? 1 : 0;
  const { n, lab, area } = components(cv, m, H, W, 8);
  if (n <= 1) return new Uint8Array(m.length);
  const b = largest(area); for (let p = 0; p < m.length; p++) m[p] = lab[p] === b ? 1 : 0;
  return blurThresh(cv, fillOuter(cv, m, H, W), H, W, k);
}
const kClean32 = (S) => Math.max(3, odd(f(S * f(0.06))));   // S a float32 value
const kClean64 = (S) => Math.max(3, odd(S * 0.06));         // S a Python float

// ------------------------------------------------------------ body_mask
// holes: the mask with real gaps kept (draw_crisp); solid: gaps filled (outline/figure). Both can be
// asked for at once: everything before that last step is shared.
export function bodyMask(cv, sam, P, H, W, { full = true, holes = false, solid = !holes } = {}) {
  let m = Uint8Array.from(sam, (v) => (v ? 1 : 0));
  if (![LSH, RSH, LHP, RHP].every((j) => fin(P[3 * j]))) { const c = clean(cv, m, H, W, kClean64(Math.max(30, Math.sqrt(sum(m)) * 0.35))); return { m: c, holes: c, solid: c, S: null }; }
  const S = bodyScale32(P);
  const envM = envelope(cv, P, H, W, 1.25, { legs: full }), env = envM.data;
  // keep only pieces of the mask that sit on the body
  let cc = components(cv, m, H, W, 8);
  const onEnv = new Float64Array(cc.n);
  for (let p = 0; p < m.length; p++) if (cc.lab[p] && env[p] > 0) onEnv[cc.lab[p]]++;
  const minA = f(f(f(0.08) * S) * f(f(0.08) * S)), keep = new Uint8Array(cc.n);
  for (let c = 1; c < cc.n; c++) if (onEnv[c] / cc.area[c] > 0.35 && cc.area[c] > minA) keep[c] = 1;
  for (let p = 0; p < m.length; p++) m[p] = keep[cc.lab[p]];
  envM.delete();
  // bridge occluders: closing, accepted only inside the body envelope and where a bone runs
  const inM = envelope(cv, P, H, W, 1.5, { legs: full }), inside = Uint8Array.from(inM.data, (v) => (v > 0 ? 1 : 0)); inM.delete();
  const B = cv.Mat.zeros(H, W, cv.CV_8UC1), t = Math.max(3, Math.trunc(f(f(0.05) * S)));
  const mid = [f(f(P[3 * LSH] + P[3 * RSH]) / 2), f(f(P[3 * LSH + 1] + P[3 * RSH + 1]) / 2)];
  const legsSeen = {};
  for (const [h, k_, a_] of [[LHP, 25, 27], [RHP, 26, 28]]) legsSeen[h] = fin(P[3 * k_]) && fin(P[3 * a_]) && P[3 * a_ + 2] > f(0.7);
  const line = (a, b) => { const pa = pt(a), pb = pt(b); cv.line(B, new cv.Point(pa[0], pa[1]), new cv.Point(pb[0], pb[1]), new cv.Scalar(1), t, cv.LINE_8, 0); };
  for (const [a, b] of [[LSH, LEL], [LEL, LWR], [RSH, REL], [REL, RWR], [LHP, 25], [25, 27], [RHP, 26], [26, 28], [LSH, LHP], [RSH, RHP], [LSH, RSH], [LHP, RHP]]) {
    if (((a === LHP && b === 25) || (a === 25 && b === 27)) && !legsSeen[LHP]) continue;
    if (((a === RHP && b === 26) || (a === 26 && b === 28)) && !legsSeen[RHP]) continue;
    if (fin(P[3 * a]) && fin(P[3 * b]) && Math.min(P[3 * a + 2], P[3 * b + 2]) > f(0.3)) line(J(P, a), J(P, b));
  }
  if (fin(P[3 * NOSE])) line(J(P, NOSE), mid);
  const bones = Uint8Array.from(B.data); B.delete();
  for (const frac of [0.14, 0.32]) {
    const k = Math.max(5, odd(f(f(frac) * S)));
    const closed = morph(cv, m, H, W, cv.MORPH_CLOSE, k);
    const add = new Uint8Array(m.length); for (let p = 0; p < m.length; p++) add[p] = closed[p] & inside[p] & (1 - m[p]);
    const c3 = components(cv, add, H, W, 8);
    if (c3.n > 1) {
      const ok = new Uint8Array(c3.n);
      for (let p = 0; p < m.length; p++) if (bones[p] && add[p]) ok[c3.lab[p]] = 1;
      const small = f(f(f(0.04) * S) * f(f(0.04) * S));
      for (let c = 0; c < c3.n; c++) if (c3.area[c] < small) ok[c] = 1;
      ok[0] = 0;
      for (let p = 0; p < m.length; p++) m[p] |= ok[c3.lab[p]];
    }
  }
  // drop detail thinner than a forearm
  m = morph(cv, m, H, W, cv.MORPH_OPEN, Math.max(3, odd(f(f(0.08) * S))));
  cc = components(cv, m, H, W, 8);
  if (cc.n <= 1) return { m, holes: m, solid: m, S };
  const b = largest(cc.area); for (let p = 0; p < m.length; p++) m[p] = cc.lab[p] === b ? 1 : 0;
  const filled = fillOuter(cv, m, H, W);
  const g = Math.max(3, odd(f(S * f(0.025))));
  const res = { S };
  if (holes) { // keep real gaps open; fill only specks and slits inside the body
    const hm = Uint8Array.from(m);
    const gap = new Uint8Array(m.length); for (let p = 0; p < m.length; p++) gap[p] = filled[p] & (1 - m[p]);
    const c2 = components(cv, gap, H, W, 4);
    const sm = new Uint8Array(c2.n), lim = f(f(f(0.06) * S) * f(f(0.06) * S));
    for (let c = 1; c < c2.n; c++) if (c2.area[c] < lim) sm[c] = 1;
    if (c2.n > 1) {
      const G = new cv.Mat(H, W, cv.CV_8UC1), gd = G.data; for (let p = 0; p < m.length; p++) gd[p] = c2.lab[p] > 0 ? 1 : 0;
      const Dt = new cv.Mat(); cv.distanceTransform(G, Dt, cv.DIST_L2, 3, cv.CV_32F);
      const dd = Dt.data32F, widest = new Float32Array(c2.n);
      for (let p = 0; p < m.length; p++) { const l = c2.lab[p]; if (dd[p] > widest[l]) widest[l] = dd[p]; }
      const wl = f(f(0.0125) * S);
      for (let c = 1; c < c2.n; c++) if (widest[c] < wl) sm[c] = 1;
      G.delete(); Dt.delete();
    }
    for (let p = 0; p < m.length; p++) hm[p] = m[p] | sm[c2.lab[p]];
    res.holes = blurThresh(cv, hm, H, W, g);
  }
  if (solid) res.solid = blurThresh(cv, filled, H, W, g);
  res.m = holes ? res.holes : res.solid;
  return res;
}

// resize(m, (w, h), INTER_AREA) > 0
export function shrink(cv, m, H, W, w, h) {
  const M = toMat(cv, m, H, W), O = new cv.Mat(); cv.resize(M, O, new cv.Size(w, h), 0, 0, cv.INTER_AREA);
  const out = Uint8Array.from(O.data, (v) => (v > 0 ? 1 : 0)); M.delete(); O.delete(); return out;
}

// ------------------------------------------------------------ contours (for the line drawing)
function contours(cv, m, H, W, mode) {
  const M = toMat(cv, m, H, W), cs = new cv.MatVector(), hi = new cv.Mat();
  cv.findContours(M, cs, hi, mode, cv.CHAIN_APPROX_NONE);
  const out = [];
  for (let k = 0; k < cs.size(); k++) { const c = cs.get(k); out.push({ pts: Int32Array.from(c.data32S), area: cv.contourArea(c, false) }); c.delete(); }
  M.delete(); cs.delete(); hi.delete(); return out;
}
// numpy pairwise sum of a float64 array (what .sum() does)
function pairwiseSum(a, lo = 0, n = a.length) {
  if (n < 8) { let r = -0; for (let i = 0; i < n; i++) r += a[lo + i]; return r; }
  if (n <= 128) {
    const r = [0, 1, 2, 3, 4, 5, 6, 7].map((j) => a[lo + j]); let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[lo + i + j];
    let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[lo + i];
    return res;
  }
  let n2 = Math.trunc(n / 2); n2 -= n2 % 8;
  return pairwiseSum(a, lo, n2) + pairwiseSum(a, lo + n2, n - n2);
}
// resample(c, step): c is float32 [x, y] pairs; returns float64 pairs
export function resample(c, step) {
  const n = c.length / 2 + 1, xs = new Float32Array(n), ys = new Float32Array(n);
  for (let k = 0; k < n - 1; k++) { xs[k] = c[2 * k]; ys[k] = c[2 * k + 1]; }
  xs[n - 1] = c[0]; ys[n - 1] = c[1];
  const d = new Float32Array(n); let acc = 0;
  for (let k = 1; k < n; k++) { const dx = f(xs[k] - xs[k - 1]), dy = f(ys[k] - ys[k - 1]); acc = f(acc + f(Math.sqrt(f(f(dx * dx) + f(dy * dy))))); d[k] = acc; }
  if (d[n - 1] < f(step * 3)) { const o = []; for (let k = 0; k < n; k++) o.push(xs[k], ys[k]); return o; }
  // np.arange(0, d[-1], step) in float32: t[i] = i * delta
  const len = Math.ceil(f(d[n - 1] / step)), delta = f(step), out = []; // numpy: the length in float32 too
  let j = 0;
  for (let i = 0; i < len; i++) {
    const t = i === 0 ? 0 : f(i * delta);
    while (j < n - 2 && d[j + 1] <= t) j++;
    if (t >= d[n - 1]) { out.push(xs[n - 1], ys[n - 1]); continue; }
    const interp = (v) => (d[j] === t ? v[j] : ((v[j + 1] - v[j]) / (d[j + 1] - d[j])) * (t - d[j]) + v[j]);
    out.push(interp(xs), interp(ys));
  }
  return out;
}
// smooth_closed(c, sigma): Gaussian along a closed loop (float64)
export function smoothClosed(c, sigma) {
  const n = c.length / 2, r = Math.trunc(f(3 * sigma)) + 1, g = new Float64Array(2 * r + 1);
  for (let k = -r; k <= r; k++) { const z = k / sigma; g[k + r] = Math.exp(-0.5 * (z * z)); }
  const s = pairwiseSum(g); for (let k = 0; k < g.length; k++) g[k] /= s;
  const out = new Array(2 * n);
  for (let ax = 0; ax < 2; ax++) for (let i = 0; i < n; i++) {
    let acc = 0; // valid convolution over the padded loop
    for (let k = 0; k < g.length; k++) { const src = (((i + k - r) % n) + n) % n; acc += c[2 * src + ax] * g[g.length - 1 - k]; }
    out[2 * i + ax] = acc;
  }
  return out;
}
// open_runs(points, keep): split a closed loop into open runs where keep is true
export function openRuns(c, keep) {
  const n = keep.length;
  if (keep.every(Boolean)) return [[...c, c[0], c[1]]];
  if (!keep.some(Boolean)) return [];
  const start = keep.indexOf(false), runs = []; let cur = [];
  for (let q = 0; q < n; q++) {
    const k = (start + q) % n;
    if (keep[k]) cur.push(c[2 * k], c[2 * k + 1]); else if (cur.length) { runs.push(cur); cur = []; }
  }
  if (cur.length) runs.push(cur);
  return runs;
}
function onBorder(c, W, H, S) {
  const d = Math.max(3.0, f(f(0.02) * S)), xr = f(W - 1 - d), yr = f(H - 1 - d), out = [];
  for (let k = 0; k < c.length; k += 2) out.push(c[k] < d || c[k + 1] < d || c[k] > xr || c[k + 1] > yr);
  return out;
}

// ------------------------------------------------------------ figure (cloud at mask scale)
// returns {cloud, small} at SW x SH (cloud for the shot window, small = _small(full) for pick_frames)
export function figure(cv, sam, P, meta, body = null) {
  const { W, H, SW, SH } = meta;
  const bm = body ?? bodyMask(cv, sam, P, H, W, { full: true }), m = bm.solid, S0 = bm.S;
  const cs = contours(cv, m, H, W, cv.RETR_EXTERNAL);
  if (!cs.length) return null;
  const full = shrink(cv, m, H, W, SW, SH);
  // outline() only returns no lines when the whole body is on the frame border
  let best = cs[0]; for (const c of cs) if (c.area > best.area) best = c;
  const S1 = S0 ?? Math.sqrt(sum(m)) * 0.35, step = Math.max(2.0, S0 ? f(S0 * f(0.012)) : S1 * 0.012);
  const c32 = Float32Array.from(best.pts);
  const sig = Math.max(1.0, S0 ? f(f(S0 * f(0.02)) / step) : S1 * 0.02 / step);
  const lines = smoothClosed(resample(c32, step), sig);
  const edge = onBorder(lines, W, H, S1);
  if (edge.some(Boolean) && !openRuns(lines, edge.map((e) => !e)).some((r) => r.length / 2 > 3)) return null;
  const sc = SW / W;
  const S = fin(P[3 * LSH]) ? f(bodyScale32(P) * f(sc)) : Math.sqrt(sum(full)) * 0.35;
  const k = Math.max(3, odd(fin(P[3 * LSH]) ? f(S * f(0.35)) : S * 0.35));
  const closed = morph(cv, full, SH, SW, cv.MORPH_CLOSE, k);
  const cloud = clean(cv, closed, SH, SW, fin(P[3 * LSH]) ? kClean32(S) : kClean64(S));
  return { cloud, small: shrink(cv, full, SH, SW, Math.trunc(SW / 4), Math.trunc(SH / 4)), area: sum(full) };
}

// pick_frames: per shot, keep a frame if its silhouette differs from the last kept by >= change %
export function pickFrames(cands, shotOf, figs, change) {
  const out = new Map();
  for (const i of cands) {
    const F = figs.get(i); if (!F) continue;
    const s = shotOf(i); if (!out.has(s)) out.set(s, { sel: [], last: null });
    const o = out.get(s), m = F.small;
    if (change > 0 && o.last) {
      let g = 0, l = 0, a = 0;
      for (let p = 0; p < m.length; p++) { if (m[p] && !o.last[p]) g++; if (!m[p] && o.last[p]) l++; a += o.last[p]; }
      if (Math.max(g, l) / Math.max(a, 1) * 100 < change) continue;
    }
    o.sel.push(i); o.last = m;
  }
  return new Map([...out].filter(([, o]) => o.sel.length).map(([s, o]) => [s, o.sel]));
}

// the shot's square window in full-resolution pixels (render)
export function shotWindow(clouds, meta) {
  const { SW, SH, W } = meta, U = new Uint8Array(SW * SH);
  for (const c of clouds) for (let p = 0; p < U.length; p++) U[p] |= c[p];
  let n = 0, x0 = Infinity, x1 = -1, y0 = Infinity, y1 = -1;
  for (let y = 0; y < SH; y++) for (let x = 0; x < SW; x++) if (U[y * SW + x]) { n++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (n < 50) return null;
  const pad = Math.trunc(0.08 * Math.max(x1 - x0, y1 - y0)) + 10;
  const X0 = Math.max(0, x0 - pad), X1 = Math.min(SW, x1 + pad), Y0 = Math.max(0, y0 - pad), Y1 = Math.min(SH, y1 + pad);
  const k = W / SW, side = Math.trunc(Math.max(X1 - X0, Y1 - Y0) * k), cx = (X0 + X1) / 2 * k, cy = (Y0 + Y1) / 2 * k;
  return [cx - side / 2, cy - side / 2, side];
}

// ------------------------------------------------------------ draw_crisp
// window [x0, y0, side] (full-res), the 8-bit tiles: silhouette, line, cloud (gray), depth, pair (BGR)
function cropTo(cv, src, H, W, ch, x0, y0, side, size) { // pad by side, take the window, INTER_AREA to size
  const type = ch === 3 ? cv.CV_8UC3 : cv.CV_8UC1, win = cv.Mat.zeros(side, side, type), wd = win.data;
  const xa = Math.max(0, x0), xb = Math.min(W, x0 + side), ya = Math.max(0, y0), yb = Math.min(H, y0 + side);
  for (let y = ya; y < yb; y++) { const so = (y * W + xa) * ch; wd.set(src.subarray(so, so + (xb - xa) * ch), ((y - y0) * side + (xa - x0)) * ch); }
  const O = new cv.Mat(); cv.resize(win, O, new cv.Size(size, size), 0, 0, cv.INTER_AREA);
  const out = Uint8Array.from(O.data); win.delete(); O.delete(); return out;
}
const ink = (v8, mul = 1) => { // (255 - clip(v / 255 * mul, 0, 1) * 255).astype(uint8), in float32
  const o = new Uint8Array(v8.length), fm = f(mul);
  for (let p = 0; p < v8.length; p++) { let c = f(v8[p] / 255); if (mul !== 1) c = f(c * fm); c = c < 0 ? 0 : c > 1 ? 1 : c; o[p] = Math.trunc(f(255 - f(c * 255))); }
  return o;
};
// body: {holes (full-size 0/1 mask), S} from bodyMask; depth: {data, w, h} half-resolution depth
export function drawCrisp(cv, body, meta, { size = 640, lineW = null, window = null, depth = null } = {}) {
  const { W, H } = meta, m = body.holes, S = body.S;
  let n = 0, x0m = Infinity, x1m = -1, y0m = Infinity, y1m = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (m[y * W + x]) { n++; if (x < x0m) x0m = x; if (x > x1m) x1m = x; if (y < y0m) y0m = y; if (y > y1m) y1m = y; }
  if (n < 50 || !S) return null;
  const cloud = fillOuter(cv, morph(cv, m, H, W, cv.MORPH_CLOSE, Math.max(3, odd(f(S * f(0.35))))), H, W);
  let x0, y0, side;
  if (window) [x0, y0, side] = window.map(Math.trunc);
  else { side = Math.trunc(Math.max(x1m - x0m, y1m - y0m) * 1.24 + 16); const cx = Math.floor((x0m + x1m) / 2), cy = Math.floor((y0m + y1m) / 2); x0 = cx - Math.floor(side / 2); y0 = cy - Math.floor(side / 2); }
  const m255 = Uint8Array.from(m, (v) => v * 255), c255 = Uint8Array.from(cloud, (v) => v * 255);
  // clean line: every contour of the silhouette, smoothed, drawn at 4x and averaged down
  const SS = 4, big = cv.Mat.zeros(size * SS, size * SS, cv.CV_8UC1), sc = size * SS / side;
  const lw = lineW ?? size / 200, minA = f(f(f(0.15) * S) * f(f(0.15) * S));
  for (const c of contours(cv, m, H, W, cv.RETR_LIST)) {
    if (f(c.area) < minA) continue;
    const step = Math.max(2.0, f(S * f(0.01)));
    const cc = smoothClosed(resample(Float32Array.from(c.pts), step), Math.max(1.0, f(f(S * f(0.01)) / step)));
    const edge = onBorder(cc, W, H, S);
    for (const r of (edge.some(Boolean) ? openRuns(cc, edge.map((e) => !e)) : [[...cc, cc[0], cc[1]]])) {
      if (r.length / 2 < 3) continue;
      const q = []; for (let k = 0; k < r.length; k += 2) q.push(Math.trunc((r[k] - x0) * sc * 4), Math.trunc((r[k + 1] - y0) * sc * 4));
      const pm = cv.matFromArray(q.length / 2, 1, cv.CV_32SC2, q), mv = new cv.MatVector(); mv.push_back(pm);
      cv.polylines(big, mv, false, new cv.Scalar(255), Math.max(1, rnd(lw * SS)), cv.LINE_AA, 2); pm.delete(); mv.delete();
    }
  }
  const L = new cv.Mat(); cv.resize(big, L, new cv.Size(size, size), 0, 0, cv.INTER_AREA);
  const line = Uint8Array.from(L.data); big.delete(); L.delete();
  const res = { size, silhouette: ink(cropTo(cv, m255, H, W, 1, x0, y0, side, size)), line: ink(line), cloud: ink(cropTo(cv, c255, H, W, 1, x0, y0, side, size), 0.45) };
  if (depth) { // the person's depth (inferno) on black, and the silhouette beside it
    const col = depthColour(cv, depth, m, H, W), dep = cropTo(cv, col, H, W, 3, x0, y0, side, size);
    res.depth = dep;
    const pair = new Uint8Array(size * size * 2 * 3);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const s = res.silhouette[y * size + x], o = (y * size * 2 + x) * 3, d = (y * size + x) * 3, o2 = (y * size * 2 + size + x) * 3;
      pair[o] = pair[o + 1] = pair[o + 2] = s; pair[o2] = dep[d]; pair[o2 + 1] = dep[d + 1]; pair[o2 + 2] = dep[d + 2];
    }
    res.pair = pair;
  }
  return res;
}

// depth_colour: half-resolution 8-bit depth -> INTER_LINEAR to W x H -> inferno, black off the person
export function depthColour(cv, depth, m, H, W) {
  const D8 = toMat(cv, depth.data, depth.h, depth.w), R = new cv.Mat(), C = new cv.Mat();
  cv.resize(D8, R, new cv.Size(W, H), 0, 0, cv.INTER_LINEAR); cv.applyColorMap(R, C, cv.COLORMAP_INFERNO);
  const col = Uint8Array.from(C.data); D8.delete(); R.delete(); C.delete();
  for (let p = 0; p < m.length; p++) if (!m[p]) col[3 * p] = col[3 * p + 1] = col[3 * p + 2] = 0;
  return col;
}

// ------------------------------------------------------------ compact storage of per-frame results
// A 0/1 mask kept as its bounding box, 1 bit per pixel.
export function packMask(m, H, W) {
  const b = bbox(m, H, W);
  if (!b) return { x0: 0, y0: 0, w: 0, h: 0, bits: new Uint8Array(0), H, W };
  const [x0, y0, x1, y1] = b, w = x1 - x0 + 1, h = y1 - y0 + 1, bits = new Uint8Array(Math.ceil(w * h / 8));
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[(y0 + y) * W + x0 + x]) { const q = y * w + x; bits[q >> 3] |= 1 << (q & 7); }
  return { x0, y0, w, h, bits, H, W };
}
export function unpackMask(p) {
  const m = new Uint8Array(p.H * p.W);
  for (let y = 0; y < p.h; y++) for (let x = 0; x < p.w; x++) { const q = y * p.w + x; if (p.bits[q >> 3] >> (q & 7) & 1) m[(p.y0 + y) * p.W + p.x0 + x] = 1; }
  return m;
}
// The half-resolution depth kept only around the person (2 px margin: enough for the 2x linear
// resize of depthColour to give the same values on the person as the whole map would).
export function packDepth(depth, mp) {
  if (!mp.w) return { ...depth, x0: 0, y0: 0, cw: 0, ch: 0, data: new Uint8Array(0) };
  const x0 = Math.max(0, Math.floor(mp.x0 / 2) - 2), y0 = Math.max(0, Math.floor(mp.y0 / 2) - 2);
  const x1 = Math.min(depth.w - 1, Math.ceil((mp.x0 + mp.w) / 2) + 2), y1 = Math.min(depth.h - 1, Math.ceil((mp.y0 + mp.h) / 2) + 2);
  const cw = x1 - x0 + 1, ch = y1 - y0 + 1, data = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) data.set(depth.data.subarray((y0 + y) * depth.w + x0, (y0 + y) * depth.w + x0 + cw), y * cw);
  return { w: depth.w, h: depth.h, x0, y0, cw, ch, data };
}
export function unpackDepth(p) {
  const out = new Uint8Array(p.w * p.h);
  for (let y = 0; y < p.ch; y++) out.set(p.data.subarray(y * p.cw, (y + 1) * p.cw), (p.y0 + y) * p.w + p.x0);
  return { data: out, w: p.w, h: p.h };
}
