// Author: Pranjal Singh Sesodia
// geom.js - the body envelope and capsules of figure_sketch.py, drawn with the same OpenCV calls
// (anti-aliased, 2-bit sub-pixel shift). P is a Float32Array of 33 joints x (x, y, visibility);
// the Python does this arithmetic in float32, and so does this file (fround on every step).

import { NOSE, LEAR, REAR, LSH, RSH, LEL, REL, LWR, RWR, LPI, RPI, LIN, RIN, LHP, RHP, rnd } from './util.js';
import { bodyScale32 } from './pose.js';

const f = Math.fround;
export const J = (P, j) => [P[3 * j], P[3 * j + 1]];
export const visOk = (P, ids, thr = 0.35) => ids.every((i) => Number.isFinite(P[3 * i]) && P[3 * i + 2] >= thr);
export const pt = (p) => [rnd(p[0]), rnd(p[1])];

// float32 2-vector helpers
const add = (a, b) => [f(a[0] + b[0]), f(a[1] + b[1])];
const sub = (a, b) => [f(a[0] - b[0]), f(a[1] - b[1])];
const mul = (a, s) => [f(a[0] * f(s)), f(a[1] * f(s))];
const div = (a, s) => [f(a[0] / f(s)), f(a[1] / f(s))];
const norm = (a) => f(Math.sqrt(f(f(a[0] * a[0]) + f(a[1] * a[1]))));
const dot = (a, b) => f(f(a[0] * b[0]) + f(a[1] * b[1]));
const pmax = (a, b) => (b > a ? b : a); // Python max(a, b): the first wins on ties

export function circle(cv, img, c, r, val = 255) {
  cv.circle(img, new cv.Point(c[0], c[1]), r, new cv.Scalar(val), -1, cv.LINE_AA, 0);
}
export function fillPoly4(cv, img, pts4, val = 255) { // points already multiplied by 4 and rounded
  const m = cv.matFromArray(pts4.length, 1, cv.CV_32SC2, pts4.flat());
  cv.fillConvexPoly(img, m, new cv.Scalar(val), cv.LINE_AA, 2); m.delete();
}

// _capsule: a, b become float64 (np.asarray(a, float)); ra, rb keep their float32 values
export function capsule(cv, img, a, b, ra, rb, val = 255) {
  a = [+a[0], +a[1]]; b = [+b[0], +b[1]];
  const d = [b[0] - a[0], b[1] - a[1]], L = Math.hypot(d[0], d[1]);
  circle(cv, img, pt(a), rnd(ra), val);
  circle(cv, img, pt(b), rnd(rb), val);
  if (L < 1e-3) return;
  const n = [-d[1] / L, d[0] / L];
  const poly = [[a[0] + n[0] * ra, a[1] + n[1] * ra], [b[0] + n[0] * rb, b[1] + n[1] * rb], [b[0] - n[0] * rb, b[1] - n[1] * rb], [a[0] - n[0] * ra, a[1] - n[1] * ra]];
  fillPoly4(cv, img, poly.map((p) => [rnd(p[0] * 4), rnd(p[1] * 4)]), val);
}

// envelope(P, shape, sc=1.0, widen, arms=True, head=True, which=('L','R'), legs) -> cv.Mat 8UC1 (caller deletes)
export function envelope(cv, P, H, W, widen = 1.0, { arms = true, head = true, which = ['L', 'R'], legs = false } = {}) {
  const E = cv.Mat.zeros(H, W, cv.CV_8UC1);
  const Q = (j) => J(P, j), S = f(bodyScale32(P));
  const shm = div(add(Q(LSH), Q(RSH)), 2), hpm = div(add(Q(LHP), Q(RHP)), 2);
  const spine = sub(shm, hpm), TL = f(norm(spine) + f(1e-6)), u = div(spine, TL), n = [f(-u[1]), u[0]];
  const chest = f(pmax(f(Math.abs(dot(sub(Q(LSH), Q(RSH)), n)) / 2), f(f(0.30) * S)) + f(f(0.05) * S));
  const waist = f(pmax(f(Math.abs(dot(sub(Q(LHP), Q(RHP)), n)) / 2), f(f(0.26) * S)) + f(f(0.03) * S));
  const cw = f(chest * f(widen)), nc = mul(mul(n, chest), widen), nw = mul(mul(n, waist), widen);
  const up = mul(mul(u, 0.12), S), mid = div(add(shm, hpm), 2), n92 = mul(mul(mul(n, 0.92), chest), widen);
  void cw;
  const pts = [Q(LSH), Q(RSH), Q(LHP), Q(RHP), add(shm, nc), sub(shm, nc), add(sub(shm, up), nc), sub(sub(shm, up), nc),
    add(hpm, nw), sub(hpm, nw), add(mid, n92), sub(mid, n92)];
  const pm = cv.matFromArray(pts.length, 1, cv.CV_32SC2, pts.flatMap((p) => [rnd(f(p[0] * 4)), rnd(f(p[1] * 4))]));
  const hull = new cv.Mat(); cv.convexHull(pm, hull, false, true);
  cv.fillConvexPoly(E, hull, new cv.Scalar(255), cv.LINE_AA, 2); pm.delete(); hull.delete();
  if (head && visOk(P, [NOSE], 0.2)) {
    const ears = [LEAR, REAR].filter((i) => visOk(P, [i], 0.1)).map(Q);
    const em = ears.length === 2 ? div(add(ears[0], ears[1]), 2) : ears.length === 1 ? ears[0] : Q(NOSE);
    const hc = div(add(Q(NOSE), em), 2), hr = f(f(f(0.30) * S) * f(widen));
    capsule(cv, E, add(shm, mul(mul(u, 0.05), S)), hc, f(f(f(0.20) * S) * f(widen)), hr);
    circle(cv, E, pt(sub(hc, mul(mul(u, 0.02), S))), Math.trunc(f(hr * f(1.08))));
  }
  const r = (k) => f(f(f(k) * S) * f(widen));
  if (arms) for (const side of which) {
    const [sh, el, wr, pi, ix] = side === 'L' ? [LSH, LEL, LWR, LPI, LIN] : [RSH, REL, RWR, RPI, RIN];
    if (!visOk(P, [el])) continue;
    capsule(cv, E, Q(sh), Q(el), r(0.17), r(0.12));
    if (visOk(P, [wr])) {
      capsule(cv, E, Q(el), Q(wr), r(0.12), r(0.085));
      const hand = visOk(P, [pi, ix], 0.2);
      const he = hand ? div(add(Q(pi), Q(ix)), 2) : add(Q(wr), mul(sub(Q(wr), Q(el)), 0.35));
      const hw = pmax(hand ? f(norm(sub(Q(pi), Q(ix))) / 2) : 0, f(f(0.07) * S));
      capsule(cv, E, Q(wr), add(he, mul(sub(he, Q(wr)), 0.25)), r(0.085), f(f(f(hw) * f(1.05)) * f(widen)));
    }
  }
  if (legs) for (const [hp, kn, an] of [[LHP, 25, 27], [RHP, 26, 28]]) {
    if (!visOk(P, [kn], 0.2)) continue;
    capsule(cv, E, Q(hp), Q(kn), r(0.24), r(0.15));
    if (visOk(P, [an], 0.2)) {
      capsule(cv, E, Q(kn), Q(an), r(0.15), r(0.10));
      circle(cv, E, pt(Q(an)), Math.trunc(r(0.18)));
    }
  }
  return E;
}
