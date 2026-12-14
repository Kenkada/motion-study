// Author: Pranjal Singh Sesodia
// depth.js - relative depth of one frame with Depth Anything V2 Small, as depth_frames does:
// infer_image (518 lower bound, multiple of 14, cubic resize in float64, ImageNet normalisation),
// bilinear back to the frame (align_corners, float32), stretched between the 1st and 99.5th
// percentile, 8 bits, INTER_AREA to half resolution.

import { run } from './runtime.js';
import { rnd } from './util.js';

const f = Math.fround;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

function multipleOf14(x, min) { // constrain_to_multiple_of(x, min_val)
  let y = rnd(x / 14) * 14;
  if (y < min) y = Math.ceil(x / 14) * 14;
  return Math.trunc(y);
}
export function netSize(W, H, size = 518) {
  let sh = size / H, sw = size / W;
  if (sw > sh) sh = sw; else sw = sh;
  return [multipleOf14(sw * W, size), multipleOf14(sh * H, size)];
}

// torch F.interpolate(bilinear, align_corners=True) on a float32 map, CPU kernel order
function upsampleAC(src, w, h, W, H) {
  const idx = (n, N) => {
    const scale = N > 1 ? f((n - 1) / (N - 1)) : 0, i0 = new Int32Array(N), i1 = new Int32Array(N), w0 = new Float32Array(N), w1 = new Float32Array(N);
    for (let o = 0; o < N; o++) {
      const real = f(scale * o), a = Math.min(Math.floor(real), n - 1), lam = Math.min(Math.max(f(real - a), 0), 1);
      i0[o] = a; i1[o] = a + (a < n - 1 ? 1 : 0); w0[o] = f(1 - lam); w1[o] = lam;
    }
    return { i0, i1, w0, w1 };
  };
  const X = idx(w, W), Y = idx(h, H), out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const ra = Y.i0[y] * w, rb = Y.i1[y] * w, wa = Y.w0[y], wb = Y.w1[y];
    for (let x = 0; x < W; x++) {
      const a = f(f(src[ra + X.i0[x]] * X.w0[x]) + f(src[ra + X.i1[x]] * X.w1[x]));
      const b = f(f(src[rb + X.i0[x]] * X.w0[x]) + f(src[rb + X.i1[x]] * X.w1[x]));
      out[y * W + x] = f(f(a * wa) + f(b * wb));
    }
  }
  return out;
}

// numpy.percentile (linear) of a sorted array, as numpy's lerp does it
function percentile(sorted, q) {
  const n = sorted.length, v = (q / 100) * (n - 1), lo = Math.floor(v), t = v - lo;
  const a = sorted[lo], b = sorted[Math.min(lo + 1, n - 1)], d = b - a;
  return t >= 0.5 ? b - d * (1 - t) : a + d * t;
}

// bgr: Uint8Array W*H*3 -> {data: Uint8Array (W/2 x H/2), w, h}
export async function depthMap(cv, bgr, W, H) {
  const [nw, nh] = netSize(W, H);
  const M = new cv.Mat(H, W, cv.CV_64FC3), md = M.data64F;
  for (let p = 0; p < W * H; p++) { md[3 * p] = bgr[3 * p + 2] / 255; md[3 * p + 1] = bgr[3 * p + 1] / 255; md[3 * p + 2] = bgr[3 * p] / 255; }
  const R = new cv.Mat(); cv.resize(M, R, new cv.Size(nw, nh), 0, 0, cv.INTER_CUBIC); M.delete();
  const rd = R.data64F, P = nw * nh, inp = new Float32Array(3 * P);
  for (let p = 0; p < P; p++) for (let c = 0; c < 3; c++) inp[c * P + p] = (rd[3 * p + c] - MEAN[c]) / STD[c];
  R.delete();
  const out = await run('depth', { image: { data: inp, dims: [1, 3, nh, nw] } });
  const t = Object.values(out)[0], dims = t.dims, oh = dims[dims.length - 2], ow = dims[dims.length - 1];
  const d = upsampleAC(t.data, ow, oh, W, H);
  const s = Float32Array.from(d).sort(), lo = percentile(s, 1), hi = percentile(s, 99.5), den = Math.max(hi - lo, 1e-6);
  const u8 = new cv.Mat(H, W, cv.CV_8UC1), ud = u8.data;
  for (let p = 0; p < W * H; p++) { let v = (d[p] - lo) / den; v = v < 0 ? 0 : v > 1 ? 1 : v; ud[p] = Math.trunc(v * 255); }
  const w2 = Math.trunc(W / 2), h2 = Math.trunc(H / 2), half = new cv.Mat();
  cv.resize(u8, half, new cv.Size(w2, h2), 0, 0, cv.INTER_AREA);
  const res = { data: Uint8Array.from(half.data), w: w2, h: h2 };
  u8.delete(); half.delete();
  return res;
}

// the whole frame's depth in colour (inferno), half resolution, BGR bytes
export function depthFull(cv, depth) {
  const D8 = new cv.Mat(depth.h, depth.w, cv.CV_8UC1); D8.data.set(depth.data);
  const C = new cv.Mat(); cv.applyColorMap(D8, C, cv.COLORMAP_INFERNO);
  const out = Uint8Array.from(C.data); D8.delete(); C.delete(); return out;
}
