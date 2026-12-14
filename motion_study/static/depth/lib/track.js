// Author: Pranjal Singh Sesodia
// track.js - every person in every frame with a track id, and the chosen person followed
// through the video: a line-by-line port of detect_track / _Tracker / _fill_between / people /
// link_subject / load / merge_shots in figure_sketch.py. Where the Python works in float32
// (numpy arrays of boxes), the same rounding is applied here (fround), so comparisons against
// thresholds come out the same.

import { run } from './runtime.js';
import { linearSumAssignment, rnd } from './util.js';

const f = Math.fround;

// ------------------------------------------------------------ YOLOX (rtmlib preprocessing)
export class Detector {
  constructor(cv, W, H) {
    this.cv = cv; this.W = W; this.H = H;
    this.ratio = Math.min(640 / H, 640 / W);
    this.rw = Math.trunc(W * this.ratio); this.rh = Math.trunc(H * this.ratio);
    this.small = new cv.Mat(); this.input = new Float32Array(3 * 640 * 640);
  }
  async detect(img) { // img: cv.Mat BGR 8UC3 of the frame
    const cv = this.cv;
    cv.resize(img, this.small, new cv.Size(this.rw, this.rh), 0, 0, cv.INTER_LINEAR);
    const d = this.small.data, inp = this.input, P = 640 * 640;
    inp.fill(114);
    for (let y = 0; y < this.rh; y++) for (let x = 0; x < this.rw; x++) {
      const s = (y * this.rw + x) * 3, o = y * 640 + x;
      inp[o] = d[s]; inp[P + o] = d[s + 1]; inp[2 * P + o] = d[s + 2];
    }
    const out = await run('yolox', { input: { data: inp, dims: [1, 3, 640, 640] } });
    const det = out.dets.data, n = out.dets.dims[1], r32 = f(this.ratio);
    const boxes = [], scores = [];
    for (let k = 0; k < n; k++) {
      const sc = det[k * 5 + 4];
      if (!(sc > 0.1)) continue;
      boxes.push([f(det[k * 5] / r32), f(det[k * 5 + 1] / r32), f(det[k * 5 + 2] / r32), f(det[k * 5 + 3] / r32)]);
      scores.push(sc);
    }
    return { boxes, scores };
  }
  delete() { this.small.delete(); }
}

// ------------------------------------------------------------ appearance (HSV histogram)
export function appearance(cv, img, b) {
  const [x0, y0, x1, y1] = b, w = f(x1 - x0), h = f(y1 - y0);
  const mx = (lo, v) => (v < lo ? lo : v);
  const ya = Math.trunc(mx(0, f(y0 + f(f(0.2) * h)))), yb = Math.trunc(mx(1, f(y0 + f(f(0.6) * h))));
  const xa = Math.trunc(mx(0, f(x0 + f(f(0.25) * w)))), xb = Math.trunc(mx(1, f(x0 + f(f(0.75) * w))));
  const Y0 = Math.min(ya, img.rows), Y1 = Math.min(yb, img.rows), X0 = Math.min(xa, img.cols), X1 = Math.min(xb, img.cols);
  const out = new Float32Array(48);
  if (Y1 <= Y0 || X1 <= X0) return out;
  const roi = img.roi(new cv.Rect(X0, Y0, X1 - X0, Y1 - Y0)), hsv = new cv.Mat(), hist = new cv.Mat(), mask = new cv.Mat(), vec = new cv.MatVector();
  cv.cvtColor(roi, hsv, cv.COLOR_BGR2HSV); vec.push_back(hsv);
  cv.calcHist(vec, [0, 1], mask, hist, [12, 4], [0, 180, 0, 256], false);
  const hd = hist.data32F; let s = 0; for (let k = 0; k < 48; k++) s = f(s + hd[k]);
  // numpy sums float32 pairwise; the histogram holds whole counts, so the sum is exact either way
  const den = s > 1e-6 ? s : f(1e-6);
  for (let k = 0; k < 48; k++) out[k] = f(hd[k] / den);
  roi.delete(); hsv.delete(); hist.delete(); mask.delete(); vec.delete();
  return out;
}
// cv2.compareHist(..., HISTCMP_BHATTACHARYYA), as 1 - distance
export function sim(a, b) {
  let s1 = 0, s2 = 0, r = 0;
  for (let k = 0; k < a.length; k++) { s1 += a[k]; s2 += b[k]; r += Math.sqrt(a[k] * b[k]); }
  s1 *= s2; s1 = Math.abs(s1) > 1.1920928955078125e-7 ? 1 / Math.sqrt(s1) : 1;
  return 1 - Math.sqrt(Math.max(1 - r * s1, 0));
}

// ------------------------------------------------------------ tracker
// IoU as numpy computes it here: track boxes in float64, detection areas in float32
function iouTD(p, b) {
  const ix = Math.max(0, Math.min(p[2], b[2]) - Math.max(p[0], b[0])), iy = Math.max(0, Math.min(p[3], b[3]) - Math.max(p[1], b[1]));
  const u = (p[2] - p[0]) * (p[3] - p[1]) + f(f(b[2] - b[0]) * f(b[3] - b[1])) - ix * iy;
  return ix * iy / Math.max(u, 1e-6);
}
export class Tracker {
  constructor(maxLost) { this.tracks = []; this.next = 0; this.maxLost = maxLost; }
  reset() { this.tracks = []; }
  step(boxes, scores) {
    for (const t of this.tracks) t.pred = t.box.map((v, k) => v + t.vel[k]);
    const out = new Array(boxes.length).fill(null); let free = this.tracks.map((_, k) => k);
    for (const [lo, hi, thr] of [[0.5, 9, 0.3], [0.1, 0.5, 0.5]]) {
      const dets = []; for (let k = 0; k < boxes.length; k++) if (lo <= scores[k] && scores[k] < hi && out[k] === null) dets.push(k);
      if (!dets.length || !free.length) continue;
      const C = free.map((t) => dets.map((d) => 1 - iouTD(this.tracks[t].pred, boxes[d])));
      const [r, c] = linearSumAssignment(C); const used = new Set();
      for (let q = 0; q < r.length; q++) {
        const a = r[q], b = c[q];
        if (C[a][b] > 1 - thr) continue;
        const t = this.tracks[free[a]], d = dets[b];
        t.vel = t.vel.map((v, k) => 0.6 * v + f(f(0.4) * f(boxes[d][k] - t.box[k])));
        t.box = boxes[d].slice(); t.lost = 0; out[d] = t.id; used.add(free[a]);
      }
      free = free.filter((x) => !used.has(x));
    }
    for (let k = 0; k < boxes.length; k++) if (out[k] === null && scores[k] >= 0.5) {
      this.tracks.push({ id: this.next, box: boxes[k].slice(), vel: [0, 0, 0, 0], lost: 0 }); out[k] = this.next++;
    }
    for (const x of free) { this.tracks[x].lost += 1; this.tracks[x].vel = this.tracks[x].vel.map((v) => v * 0.5); }
    this.tracks = this.tracks.filter((t) => t.lost <= this.maxLost);
    return out;
  }
}

// ------------------------------------------------------------ the people pass
// onFrame(i, img, info) is called for every frame (for the live view); returns the track data
export async function detectTrack(cv, video, { onFrame, onProgress, signal } = {}) {
  const W = video.W, H = video.H, fps = video.fps;
  const stride = Math.max(1, rnd(fps / 15)); // Python's round(): halves go to even
  const trk = new Tracker(Math.max(2, Math.trunc(fps * 1.5 / stride)));
  const det = new Detector(cv, W, H);
  const rows = [], apps = [], thumbs = []; const cuts = new Set();
  let prev = null, lastDet = -1e9, fi = 0;
  const img = new cv.Mat(H, W, cv.CV_8UC3), gray = new cv.Mat(), small = new cv.Mat();
  try {
    for await (const { f: fr, bgr } of video.all()) {
      if (signal?.aborted) throw new DOMException('stopped', 'AbortError');
      img.data.set(bgr);
      cv.cvtColor(img, gray, cv.COLOR_BGR2GRAY); cv.resize(gray, small, new cv.Size(64, 36), 0, 0, cv.INTER_LINEAR);
      const th = Uint8Array.from(small.data);
      let cut = false;
      if (prev) { let s = 0; for (let k = 0; k < th.length; k++) s += Math.abs(th[k] - prev[k]); cut = s / th.length > 18; }
      if (cut) { trk.reset(); cuts.add(fi); }
      prev = th; thumbs.push(th);
      let found = null;
      if (cut || fi - lastDet >= stride) {
        const { boxes, scores } = await det.detect(img); lastDet = fi;
        const ids = trk.step(boxes, scores);
        ids.forEach((tid, k) => { if (tid === null) return; rows.push([fi, tid, ...boxes[k], scores[k]]); apps.push(appearance(cv, img, boxes[k])); });
        found = boxes.map((b, k) => ({ box: b, score: scores[k], id: ids[k] }));
      }
      await onFrame?.(fi, img, { found, cut });
      fi++;
      if (onProgress && fi % 5 === 0) onProgress(fi / video.N, `finding people ${fi}/${video.N}`);
    }
  } finally { img.delete(); gray.delete(); small.delete(); det.delete(); }
  const filled = fillBetween(rows.map((r) => r.map(f)), apps, stride, cuts);
  const meta = { fps, W, H, N: fi, SW: 960, SH: Math.round(H * 960 / W), stride };
  return { rows: filled.rows, app: filled.apps, thumbs, meta };
}

export function fillBetween(R, A, stride, cuts) {
  if (stride <= 1 || !R.length) return { rows: R, apps: A };
  const cutList = [...cuts].sort((a, b) => a - b);
  const outR = R.slice(), outA = A.slice();
  const tids = [...new Set(R.map((r) => r[1]))].sort((a, b) => a - b);
  for (const t of tids) {
    const k = []; R.forEach((r, q) => { if (r[1] === t) k.push(q); }); k.sort((a, b) => R[a][0] - R[b][0]);
    for (let q = 0; q + 1 < k.length; q++) {
      const a = k[q], b = k[q + 1], f0 = Math.trunc(R[a][0]), f1 = Math.trunc(R[b][0]);
      if (f1 - f0 <= 1 || f1 - f0 > stride) continue;
      if (cutList.some((c) => c > f0 && c <= f1)) continue;
      for (let fr = f0 + 1; fr < f1; fr++) {
        const w = (fr - f0) / (f1 - f0), w0 = f(1 - w), w1 = f(w);
        const row = R[a].map((v, j) => f(f(v * w0) + f(R[b][j] * w1))); row[0] = fr; row[1] = t;
        outR.push(row); outA.push(A[w < 0.5 ? a : b]);
      }
    }
  }
  const o = outR.map((_, q) => q).sort((x, y) => outR[x][0] - outR[y][0] || outR[x][1] - outR[y][1]);
  return { rows: o.map((q) => outR[q]), apps: o.map((q) => outA[q]) };
}

// ------------------------------------------------------------ choosing the person
export function inside32(a, b) {
  const ix = Math.max(0, f(Math.min(a[2], b[2]) - Math.max(a[0], b[0]))), iy = Math.max(0, f(Math.min(a[3], b[3]) - Math.max(a[1], b[1])));
  return f(f(ix * iy) / Math.max(f(f(a[2] - a[0]) * f(a[3] - a[1])), 1e-6));
}
export function partTracks(R) {
  const byF = new Map(); for (const r of R) { if (!byF.has(r[0])) byF.set(r[0], []); byF.get(r[0]).push(r); }
  const parts = new Set();
  for (const tid of [...new Set(R.map((r) => r[1]))].sort((a, b) => a - b)) {
    const r = R.filter((x) => x[1] === tid); let hits = 0;
    for (const row of r) {
      const a = f(f(row[4] - row[2]) * f(row[5] - row[3]));
      if (byF.get(row[0]).some((o) => o[1] !== tid && f(f(o[4] - o[2]) * f(o[5] - o[3])) > f(1.5 * a) && inside32(row.slice(2, 6), o.slice(2, 6)) > 0.85)) hits++;
    }
    if (hits > 0.6 * r.length) parts.add(tid);
  }
  return parts;
}
export function people(T) {
  const R = T.rows, parts = partTracks(R), out = [];
  for (const tid of [...new Set(R.map((r) => r[1]))].sort((a, b) => a - b)) {
    const r = R.filter((x) => x[1] === tid);
    if (r.length < 5 || parts.has(tid)) continue;
    const area = r.map((x) => f(f(f(x[4] - x[2]) * f(x[5] - x[3])) * x[6]));
    let k = 0; area.forEach((v, q) => { if (v > area[k]) k = q; });
    out.push({ id: tid, first: Math.min(...r.map((x) => x[0])), last: Math.max(...r.map((x) => x[0])), seen: r.length,
      frame: r[k][0], box: r[k].slice(2, 6).map((v) => Math.round(v * 10) / 10), weight: area.reduce((s, v) => s + v, 0) });
  }
  return out.sort((a, b) => b.weight - a.weight);
}
export function trackAt(T, frame, x, y) {
  let best = null;
  for (const q of T.rows) if (q[0] === frame && q[2] <= x && x <= q[4] && q[3] <= y && y <= q[5]) {
    const a = (q[4] - q[2]) * (q[5] - q[3]); if (!best || a < best[0] || (a === best[0] && q[1] < best[1])) best = [a, q[1]];
  }
  return best ? best[1] : null;
}

function median32(vals) { // np.median of a float32 column
  const a = Float32Array.from(vals).sort(), n = a.length;
  return n % 2 ? a[(n - 1) / 2] : f(f(a[n / 2 - 1] + a[n / 2]) / 2);
}
export function linkSubject(T, tid, maxGapS = 4.0, minSim = 0.55) {
  const R = T.rows, A = T.app, fps = T.meta.fps, f32fps = f(fps);
  const tr = new Map();
  for (const t of [...new Set(R.map((r) => r[1]))].sort((a, b) => a - b)) {
    const k = []; R.forEach((r, q) => { if (r[1] === t) k.push(q); });
    const ks = k.slice().sort((a, b) => R[a][0] - R[b][0]);
    const ref = new Float32Array(48); for (let j = 0; j < 48; j++) ref[j] = median32(k.map((q) => A[q][j]));
    tr.set(t, { r: ks.map((q) => R[q]), app: ks.map((q) => A[q]), ref });
  }
  const ref = tr.get(tid).ref, chain = [tid];
  const framesOf = (c) => { const s = new Set(); for (const t of c) for (const r of tr.get(t).r) s.add(r[0]); return s; };
  for (const dir of [1, -1]) {
    for (;;) {
      const used = framesOf(chain);
      const edge = chain.reduce((best, t) => {
        if (best === null) return t;
        const v = dir > 0 ? tr.get(t).r.at(-1)[0] : tr.get(t).r[0][0], bv = dir > 0 ? tr.get(best).r.at(-1)[0] : tr.get(best).r[0][0];
        return (dir > 0 ? v > bv : v < bv) ? t : best;
      }, null);
      const er = dir > 0 ? tr.get(edge).r.at(-1) : tr.get(edge).r[0];
      let best = null;
      for (const [t, d] of tr) {
        if (chain.includes(t) || d.r.length < 5) continue;
        const sr = dir > 0 ? d.r[0] : d.r.at(-1);
        const gap = f(f(sr[0] - er[0]) * dir);
        if (!(0 < gap && gap <= maxGapS * fps)) continue;
        let together = 0; for (const r of d.r) if (used.has(r[0])) together++;
        if (together > 2) continue;
        const s = sim(d.ref, ref);
        const hgt = f(er[5] - er[3]), h = hgt > 1 ? hgt : 1;
        const dx = f(f(f(f(sr[2] + sr[4]) - er[2]) - er[4]) / 2), dy = f(f(f(f(sr[3] + sr[5]) - er[3]) - er[5]) / 2);
        const dist = f(f(Math.hypot(dx, dy)) / h);
        if (s < minSim || dist > f(f(0.6) + f(f(gap / f32fps) * f(0.8)))) continue;
        const score = f(f(s) - f(f(0.15) * dist));
        if (best === null || score > best[0]) best = [score, t];
      }
      if (best === null) break;
      chain.push(best[1]);
    }
  }
  const boxes = new Map();
  for (const t of chain) {
    const { r, app } = tr.get(t);
    r.forEach((row, q) => { if (sim(app[q], ref) < 0.35) return; boxes.set(row[0], row.slice(2, 6)); });
  }
  return { track: tid, chain, boxes };
}

// ------------------------------------------------------------ shots
function nz(cv, x) { // GaussianBlur(sigma 1) then standardise, on a 36x64 float32 thumbnail
  const m = cv.matFromArray(36, 64, cv.CV_32F, Array.from(x)), o = new cv.Mat();
  cv.GaussianBlur(m, o, new cv.Size(0, 0), 1, 0, cv.BORDER_DEFAULT);
  const v = Float32Array.from(o.data32F); m.delete(); o.delete();
  let s = 0; for (const a of v) s += a; const mean = f(s / v.length);
  let q = 0; for (const a of v) q += (a - mean) * (a - mean); const sd = f(Math.sqrt(q / v.length));
  return v.map((a) => f(f(a - mean) / f(sd + 1e-6)));
}
function medianStack(list) { // np.median over frames, per pixel (float32)
  const out = new Float32Array(2304);
  for (let p = 0; p < 2304; p++) out[p] = median32(list.map((t) => t[p]));
  return out;
}
export function mergeShots(cv, shot, thumbs, thr = 0.175, tiny = 20) {
  const ids = [...new Set(shot)].sort((a, b) => a - b);
  const members = (s) => { const o = []; shot.forEach((v, i) => { if (v === s) o.push(thumbs[i]); }); return o; };
  const bgdiff = (a, b) => {
    const A = nz(cv, medianStack(members(a).slice(-8))), B = nz(cv, medianStack(members(b).slice(0, 8)));
    const df = A.map((v, k) => Math.abs(f(v - B[k]))).sort(); const n = Math.trunc(df.length * 0.6);
    let s = 0; for (let k = 0; k < n; k++) s += df[k]; return s / n;
  };
  const diffs = []; for (let k = 0; k + 1 < ids.length; k++) diffs.push(bgdiff(ids[k], ids[k + 1]));
  const join = diffs.map((d) => d < thr);
  ids.forEach((sid, k) => {
    if (shot.filter((v) => v === sid).length >= tiny) return;
    const left = k > 0 ? diffs[k - 1] : 9, right = k < diffs.length ? diffs[k] : 9;
    if (Math.min(left, right) < 0.3) { if (left <= right) join[k - 1] = true; else join[k] = true; }
  });
  const nw = shot.slice(); let cur = ids[0];
  ids.slice(1).forEach((b, k) => { if (!join[k]) cur = b; shot.forEach((v, i) => { if (v === b) nw[i] = cur; }); });
  const uniq = [...new Set(nw)].sort((a, b) => a - b);
  return nw.map((v) => uniq.indexOf(v));
}
export function shots(cv, thumbs) {
  let c = 0; const shot = thumbs.map((t, i) => {
    if (i > 0) { let s = 0; const p = thumbs[i - 1]; for (let k = 0; k < t.length; k++) s += Math.abs(t[k] - p[k]); if (s / t.length > 18) c++; }
    return c;
  });
  return mergeShots(cv, shot, thumbs);
}

// ------------------------------------------------------------ everything known about the subject
export function loadSubject(cv, T, link) {
  const n = T.meta.N, boxes = Array.from({ length: n }, () => null), others = new Map();
  for (const [fr, b] of link.boxes) boxes[fr] = b;
  const sel = new Set(link.chain);
  for (const row of T.rows) if (!sel.has(row[1]) || !boxes[row[0]]) {
    if (!others.has(row[0])) others.set(row[0], []); others.get(row[0]).push(row.slice(2, 6));
  }
  return { meta: T.meta, shot: shots(cv, T.thumbs), boxes, others, chain: link.chain, track: link.track };
}

export function candidates(D, every = 20) {
  const out = new Set(), shotIds = [...new Set(D.shot)];
  for (const s of shotIds) {
    const idx = []; D.shot.forEach((v, i) => { if (v === s) idx.push(i); });
    for (const i of idx) if ((i - idx[0]) % every === 0) out.add(i);
  }
  return [...out].filter((i) => D.boxes[i]).sort((a, b) => a - b);
}
