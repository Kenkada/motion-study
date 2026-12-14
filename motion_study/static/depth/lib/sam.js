// Author: Pranjal Singh Sesodia
// sam.js - SAM 2.1 (base+) masks of the subject, ported from figure_sketch.py's refine():
// SAM2ImagePredictor's preprocessing (ToTensor, antialiased bilinear resize to 1024, ImageNet
// normalisation), prompts given as points (box corners labelled 2 and 3 first), low-res masks
// upsampled bilinearly to the crop and cut at 0; _Crop, _best_mask, _sam_one, _leg_seen and
// the part completion of _refine_frames. Masks are full-frame Uint8Array (0/1).

import { run } from './runtime.js';
import { NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHP, RHP, LIN, RIN } from './util.js';
import { bodyScale32 } from './pose.js';
import { envelope, capsule, J } from './geom.js';
import { inside32 } from './track.js';

const f = Math.fround;
const MEAN = [0.485, 0.456, 0.406].map(f), STD = [0.229, 0.224, 0.225].map(f);

// torch.nn.functional.interpolate(..., mode='bilinear', antialias=True, align_corners=False)
// weights, as PyTorch computes them (float32)
function aaWeights(inSize, outSize) {
  const scale = f(inSize / outSize), support = scale >= 1 ? f(1.0 * scale) : f(1.0), inv = scale >= 1 ? f(1 / scale) : f(1);
  const xmin = new Int32Array(outSize), xsize = new Int32Array(outSize), W = [];
  for (let i = 0; i < outSize; i++) {
    const center = f(scale * (i + 0.5));
    const a = Math.max(Math.trunc(f(center - support) + 0.5), 0), b = Math.min(Math.trunc(f(center + support) + 0.5), inSize);
    xmin[i] = a; xsize[i] = b - a;
    const w = new Float32Array(b - a); let tot = f(0);
    for (let j = 0; j < b - a; j++) {
      let x = f((f((j + a) - center) + 0.5) * inv); if (x < 0) x = -x;
      const v = x < 1 ? f(1 - x) : 0; w[j] = v; tot = f(tot + v);
    }
    if (tot !== 0) for (let j = 0; j < w.length; j++) w[j] = f(w[j] / tot);
    W.push(w);
  }
  return { xmin, xsize, W };
}
// crop RGB (h x w x 3, uint8) -> normalised 1x3x1024x1024 float32
export function samInput(rgb, w, h) {
  const R = 1024, hx = aaWeights(w, R), vy = aaWeights(h, R);
  const tmp = new Float32Array(3 * h * R), out = new Float32Array(3 * R * R);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < h; y++) for (let x = 0; x < R; x++) { // horizontal first
      const a = hx.xmin[x], ws = hx.W[x]; let t = f(f(rgb[(y * w + a) * 3 + c] / 255) * ws[0]);
      for (let j = 1; j < ws.length; j++) t = f(t + f(f(rgb[(y * w + a + j) * 3 + c] / 255) * ws[j]));
      tmp[(c * h + y) * R + x] = t;
    }
    for (let y = 0; y < R; y++) {
      const a = vy.xmin[y], ws = vy.W[y];
      for (let x = 0; x < R; x++) {
        let t = f(tmp[(c * h + a) * R + x] * ws[0]);
        for (let j = 1; j < ws.length; j++) t = f(t + f(tmp[(c * h + a + j) * R + x] * ws[j]));
        out[(c * R + y) * R + x] = f(f(t - MEAN[c]) / STD[c]);
      }
    }
  }
  return out;
}

// bilinear upsampling (align_corners=False) of a 256x256 logit map to h x w, thresholded at 0,
// written into a full-frame mask at (x0, y0)
function lin(inSize, outSize) {
  const scale = f(inSize / outSize), i0 = new Int32Array(outSize), i1 = new Int32Array(outSize), l0 = new Float32Array(outSize), l1 = new Float32Array(outSize);
  for (let d = 0; d < outSize; d++) {
    let s = f(f(scale * f(d + 0.5)) - 0.5); if (s < 0) s = 0;
    const k = Math.min(Math.floor(s), inSize - 1), lam = Math.min(Math.max(f(s - k), 0), 1);
    i0[d] = k; i1[d] = k + (k < inSize - 1 ? 1 : 0); l1[d] = lam; l0[d] = f(1 - lam);
  }
  return { i0, i1, l0, l1 };
}
function upsampleInto(logits, off, w, h, full, W, x0, y0) {
  const X = lin(256, w), Y = lin(256, h);
  for (let y = 0; y < h; y++) {
    const r0 = off + Y.i0[y] * 256, r1 = off + Y.i1[y] * 256, h0 = Y.l0[y], h1 = Y.l1[y], o = (y0 + y) * W + x0;
    for (let x = 0; x < w; x++) {
      const a = X.i0[x], b = X.i1[x], w0 = X.l0[x], w1 = X.l1[x];
      const t0 = f(f(logits[r0 + a] * w0) + f(logits[r0 + b] * w1)), t1 = f(f(logits[r1 + a] * w0) + f(logits[r1 + b] * w1));
      full[o + x] = f(f(t0 * h0) + f(t1 * h1)) > 0 ? 1 : 0;
    }
  }
}

// _Crop: SAM on a close-up of the subject; prompts and masks in full-frame coordinates
export class Crop {
  constructor(bgr, W, H, box, margin = 0.3) {
    const w = box[2] - box[0], h = box[3] - box[1], m = margin * Math.max(w, h);
    this.x0 = Math.trunc(Math.max(0, box[0] - m)); this.y0 = Math.trunc(Math.max(0, box[1] - m));
    this.x1 = Math.trunc(Math.min(W, box[2] + m)); this.y1 = Math.trunc(Math.min(H, box[3] + m));
    this.W = W; this.H = H; this.cw = this.x1 - this.x0; this.ch = this.y1 - this.y0;
    const rgb = new Uint8Array(this.cw * this.ch * 3);
    for (let y = 0; y < this.ch; y++) for (let x = 0; x < this.cw; x++) {
      const s = ((this.y0 + y) * W + this.x0 + x) * 3, d = (y * this.cw + x) * 3;
      rgb[d] = bgr[s + 2]; rgb[d + 1] = bgr[s + 1]; rgb[d + 2] = bgr[s];
    }
    this.rgb = rgb;
  }
  async init() {
    const o = await run('samEnc', { image: { data: samInput(this.rgb, this.cw, this.ch), dims: [1, 3, 1024, 1024] } });
    this.emb = o.image_embed; this.hr0 = o.high_res_0; this.hr1 = o.high_res_1; this.rgb = null;
    return this;
  }
  // box: 4 numbers (float32 values), points: [[x, y]...] (float32 values), labels; returns {masks, scores}
  async predict({ box = null, points = [], labels = [], multi = false }) {
    const ox = f(this.x0), oy = f(this.y0), cw = this.cw, ch = this.ch;
    const coords = [], labs = [];
    const tx = (x) => f(f(x / cw) * 1024), ty = (y) => f(f(y / ch) * 1024);
    if (box) {
      const b = [f(f(box[0]) - ox), f(f(box[1]) - oy), f(f(box[2]) - ox), f(f(box[3]) - oy)];
      const lim = [cw - 1, ch - 1, cw - 1, ch - 1], c = b.map((v, k) => (v < 0 ? 0 : v > lim[k] ? lim[k] : v));
      coords.push(tx(c[0]), ty(c[1]), tx(c[2]), ty(c[3])); labs.push(2, 3);
    }
    points.forEach((p, k) => { coords.push(tx(f(f(p[0]) - ox)), ty(f(f(p[1]) - oy))); labs.push(labels[k]); });
    const n = labs.length;
    const out = await run(multi ? 'samDecMulti' : 'samDecSingle', {
      image_embed: this.emb, high_res_0: this.hr0, high_res_1: this.hr1,
      point_coords: { data: Float32Array.from(coords), dims: [1, n, 2] }, point_labels: { type: 'int32', data: Int32Array.from(labs), dims: [1, n] },
    });
    const lm = out.low_res_masks, K = lm.dims[1], masks = [];
    for (let k = 0; k < K; k++) {
      const full = new Uint8Array(this.W * this.H);
      upsampleInto(lm.data, k * 65536, cw, ch, full, this.W, this.x0, this.y0); masks.push(full);
    }
    return { masks, scores: Float32Array.from(out.iou.data) };
  }
  release() { for (const t of [this.emb, this.hr0, this.hr1]) t?.dispose?.(); }
}

// ------------------------------------------------------------ helpers
const sumMask = (m) => { let s = 0; for (let k = 0; k < m.length; k++) s += m[k]; return s; };
function toMat(cv, m, H, W) { const M = new cv.Mat(H, W, cv.CV_8UC1); M.data.set(m); return M; }
function linspaceNp(a, b, n) { // numpy.linspace
  if (n === 1) return [a];
  const step = (b - a) / (n - 1), o = []; for (let k = 0; k < n; k++) o.push(k * step + a); o[n - 1] = b; return o;
}
export function along(P, a, b, n = 4) {
  return linspaceNp(0.15, 0.85, n).map((t) => [f(P[3 * a] + f(f(P[3 * b] - P[3 * a]) * f(t))), f(P[3 * a + 1] + f(f(P[3 * b + 1] - P[3 * a + 1]) * f(t)))]);
}

// _leg_seen: the far end of the thigh/shin looks like its near end (same clothes or skin)
export function legSeen(cv, img, P, hip, knee) {
  const S = bodyScale32(P), r = Math.max(3, Math.trunc(f(f(0.05) * S))), H = img.rows, W = img.cols;
  const patch = (t) => {
    const x = Math.trunc(f(P[3 * hip] + f(f(P[3 * knee] - P[3 * hip]) * f(t)))), y = Math.trunc(f(P[3 * hip + 1] + f(f(P[3 * knee + 1] - P[3 * hip + 1]) * f(t))));
    if (!(x >= 0 && x < W && y >= 0 && y < H)) return null;
    const ya = Math.max(0, y - r), yb = Math.min(H, y + r), xa = Math.max(0, x - r), xb = Math.min(W, x + r);
    if (yb <= ya || xb <= xa) return null;
    const roi = img.roi(new cv.Rect(xa, ya, xb - xa, yb - ya)), lab = new cv.Mat();
    cv.cvtColor(roi, lab, cv.COLOR_BGR2Lab); const d = Uint8Array.from(lab.data); roi.delete(); lab.delete();
    const med = []; for (let c = 0; c < 3; c++) { const v = []; for (let k = c; k < d.length; k += 3) v.push(d[k]); v.sort((p, q) => p - q); const n = v.length; med.push(n % 2 ? v[(n - 1) / 2] : f((v[n / 2 - 1] + v[n / 2]) / 2)); }
    return med;
  };
  const a = patch(0.25), b = patch(0.85);
  if (!a || !b) return false;
  const d = f(Math.sqrt(f(f(f(f(a[0] - b[0]) ** 2) + f(f(a[1] - b[1]) ** 2)) + f(f(a[2] - b[2]) ** 2))));
  return d < 28;
}

// _best_mask
async function bestMask(cv, pred, P, boxes, pts, neg, H, W) {
  const havePose = [LSH, RSH, LHP, RHP].every((j) => Number.isFinite(P[3 * j]));
  let env = null;
  if (havePose) { const E = envelope(cv, P, H, W, 1.3, { legs: true }); env = new Uint8Array(E.data.length); for (let k = 0; k < env.length; k++) env[k] = E.data[k] > 0 ? 1 : 0; E.delete(); }
  const points = [...pts, ...neg], labels = [...pts.map(() => 1), ...neg.map(() => 0)];
  const S = havePose ? bodyScale32(P) : 0.3 * (boxes[0][3] - boxes[0][1]);
  const k = Math.max(3, Math.trunc(havePose ? f(f(0.04) * S) : 0.04 * S) | 1), el = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(k, k));
  let best = null, bs = -9;
  for (const box of boxes) {
    const { masks, scores } = await pred.predict({ box, points, labels, multi: true });
    for (let q = 0; q < masks.length; q++) {
      const m = masks[q], a = sumMask(m);
      if (a < 100) continue;
      const M = toMat(cv, m, H, W), C = new cv.Mat(); cv.morphologyEx(M, C, cv.MORPH_CLOSE, el);
      let cl = 0; const cd = C.data; for (let p = 0; p < cd.length; p++) if (cd[p]) cl++;
      M.delete(); C.delete();
      const holes = cl - a;
      let fit = 0.5;
      if (env) { let i = 0, u = 0; for (let p = 0; p < m.length; p++) { const x = m[p], e = env[p]; if (x & e) i++; if (x | e) u++; } fit = i / Math.max(u, 1); }
      const score = fit - 1.5 * holes / a + 0.3 * scores[q];
      if (score > bs) { best = m; bs = score; }
    }
  }
  el.delete();
  return best || new Uint8Array(W * H);
}

async function samOne(pred, box, pts) {
  const { masks } = await pred.predict({ box: box.map(f), points: pts, labels: pts.map(() => 1), multi: false });
  return masks[0];
}

// one sketch frame: the subject's exact mask (refine / _refine_frames). img: cv.Mat BGR; bgr: its bytes
export async function refineFrame(cv, img, bgr, P, box0, ext, others, onCrop) {
  const H = img.rows, W = img.cols;
  const PTS = [NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHP, RHP, LIN, RIN];
  const ok = (j) => Number.isFinite(P[3 * j]) && P[3 * j + 2] > 0.5;
  const pts = PTS.filter(ok).map((j) => J(P, j));
  if (Number.isFinite(P[3 * LSH]) && Number.isFinite(P[3 * RSH]))
    for (const [hp, kn] of [[LHP, 25], [RHP, 26]]) if (ok(hp) && ok(kn) && legSeen(cv, img, P, hp, kn)) pts.push(J(P, kn));
  let box = [...box0].map(Number);
  if (ext && ext.every(Number.isFinite)) box = [...ext].map(Number);
  if (pts.length) {
    const w = box[2] - box[0], h = box[3] - box[1], mg = 0.04 * Math.max(w, h);
    const mn = [Math.min(...pts.map((p) => p[0])), Math.min(...pts.map((p) => p[1]))], mx = [Math.max(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[1]))];
    box = [Math.min(box[0], mn[0] - mg), Math.min(box[1], mn[1] - mg), Math.max(box[2], mx[0] + mg), Math.max(box[3], mx[1] + mg)];
  }
  const lim = [W - 1, H - 1, W - 1, H - 1], clip = (b) => b.map((v, k) => Math.min(Math.max(v, 0), lim[k]));
  box = clip(box);
  const w_ = box[2] - box[0], h_ = box[3] - box[1];
  const loose = clip([box[0] - 0.08 * w_, box[1] - 0.05 * h_, box[2] + 0.08 * w_, box[3] + 0.05 * h_]);
  const pred = await new Crop(bgr, W, H, loose).init();
  onCrop?.(pred);
  try {
    let m = await bestMask(cv, pred, P, [box, loose], pts, [], H, W);
    // other people swallowed by the mask: ask again with a 'not this' point on them
    const neg = [];
    for (const ob of others || []) {
      if (inside32(ob, box0) > 0.85) continue;
      const [x0, y0, x1, y1] = ob.map((v, k) => Math.min(Math.max(Math.trunc(v), 0), lim[k]));
      const ya = y0 + Math.floor((y1 - y0) / 5), yb = y1 - Math.floor((y1 - y0) / 3), xa = x0 + Math.floor((x1 - x0) / 4), xb = x1 - Math.floor((x1 - x0) / 4);
      if (yb <= ya || xb <= xa) continue;
      let s = 0; for (let y = ya; y < yb; y++) for (let x = xa; x < xb; x++) s += m[y * W + x];
      if (s / ((yb - ya) * (xb - xa)) > 0.3) {
        const c = [f(f(ob[0] + ob[2]) / 2), f(ob[1] + f(f(0.4) * f(ob[3] - ob[1])))];
        const dmin = pts.length ? Math.min(...pts.map((p) => f(Math.sqrt(f(f(f(p[0] - c[0]) ** 2) + f(f(p[1] - c[1]) ** 2)))))) : Infinity;
        if (!pts.length || dmin > 0.08 * (box[3] - box[1])) neg.push(c);
      }
    }
    if (neg.length) m = await bestMask(cv, pred, P, [box, loose], pts, neg, H, W);
    if (Number.isFinite(P[3 * LSH]) && Number.isFinite(P[3 * RSH])) {
      const S = bodyScale32(P);
      const parts = [];
      for (const ch of [[LSH, LEL, LWR, LIN], [RSH, REL, RWR, RIN]]) for (let k = 0; k < 3; k++) parts.push([ch[k], ch[k + 1], ch[k + 1] === LIN || ch[k + 1] === RIN ? 0.16 : 0.13]);
      for (const [hp, kn, an] of [[LHP, 25, 27], [RHP, 26, 28]]) if (ok(hp) && ok(kn) && legSeen(cv, img, P, hp, kn)) {
        parts.push([hp, kn, 0.2]);
        if (ok(an) && P[3 * an + 2] > f(0.6) && legSeen(cv, img, P, kn, an)) parts.push([kn, an, 0.14]);
      }
      for (const [a, b, rr] of parts) {
        if (!(ok(a) && ok(b))) continue;
        const samp = along(P, a, b, 6).map((p) => [Math.trunc(p[0]), Math.trunc(p[1])]).filter((p) => p[0] >= 0 && p[1] >= 0 && p[0] < W && p[1] < H);
        if (!samp.length || samp.reduce((s, p) => s + m[p[1] * W + p[0]], 0) / samp.length >= 0.8) continue;
        const lp = [J(P, a), J(P, b), ...along(P, a, b, 3)];
        const r = f(f(0.35) * S);
        const lb = [f(Math.min(...lp.map((p) => p[0])) - r), f(Math.min(...lp.map((p) => p[1])) - r), f(Math.max(...lp.map((p) => p[0])) + r), f(Math.max(...lp.map((p) => p[1])) + r)].map((v, k) => Math.min(Math.max(v, 0), lim[k]));
        const lm = await samOne(pred, lb, lp);
        const cor = cv.Mat.zeros(H, W, cv.CV_8UC1), rb = f(f(rr) * S);
        capsule(cv, cor, J(P, a), J(P, b), f(rb * f(1.3)), rb, 1);
        const cd = cor.data; for (let p = 0; p < m.length; p++) if (lm[p] && cd[p]) m[p] = 1;
        cor.delete();
      }
      if ([LSH, RSH, LHP, RHP].every(ok)) {
        const quad = [LSH, RSH, RHP, LHP].map((j) => J(P, j));
        const c = [f(f(f(f(f(quad[0][0] + quad[1][0]) + quad[2][0]) + quad[3][0])) / 4), f(f(f(f(quad[0][1] + quad[1][1]) + quad[2][1]) + quad[3][1]) / 4)];
        const scaled = (s) => quad.map((q) => [f(c[0] + f(f(q[0] - c[0]) * f(s))), f(c[1] + f(f(q[1] - c[1]) * f(s)))]);
        const poly = (pts2, val) => { const M = cv.Mat.zeros(H, W, cv.CV_8UC1), pm = cv.matFromArray(4, 1, cv.CV_32SC2, pts2.flatMap((p) => [Math.trunc(p[0]), Math.trunc(p[1])])); cv.fillConvexPoly(M, pm, new cv.Scalar(val), cv.LINE_8, 0); pm.delete(); return M; };
        const tq = poly(scaled(0.7), 1); let n = 0, cov = 0; const td = tq.data;
        for (let p = 0; p < td.length; p++) if (td[p]) { n++; cov += m[p]; }
        tq.delete();
        if (n && cov / n < 0.8) {
          const tp = [c, ...scaled(0.45)];
          const r = f(f(0.1) * S);
          const lb = [f(Math.min(...quad.map((p) => p[0])) - r), f(Math.min(...quad.map((p) => p[1])) - r), f(Math.max(...quad.map((p) => p[0])) + r), f(Math.max(...quad.map((p) => p[1])) + r)].map((v, k) => Math.min(Math.max(v, 0), lim[k]));
          const lm = await samOne(pred, lb, tp);
          const out = poly(scaled(1.15), 1), od = out.data;
          for (let p = 0; p < m.length; p++) if (lm[p] && od[p]) m[p] = 1;
          out.delete();
        }
      }
    }
    return m;
  } finally { pred.release(); }
}
