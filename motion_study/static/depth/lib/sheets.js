// Author: Pranjal Singh Sesodia
// sheets.js - the grids of figure_sketch._grid (all drawings on one sheet, in time order, captioned
// with time and frame, drawn with OpenCV's own text), the overlaps of every drawing (still and as a
// GIF building up), and PNGs.

import { drawCrisp, unpackMask, unpackDepth } from './figure.js';
import { encodeGif, greyPalette, ColourTable } from './gif.js';

// Python's f'{x:.2f}': like toFixed, but exact halves go to the even digit
export function fmt2(x) {
  const s = x.toFixed(2);
  if (Number.isInteger(x * 200) && !Number.isInteger(x * 100)) { // exactly half-way between two
    const lo = Math.floor(x * 100), even = lo % 2 === 0 ? lo : lo + 1;
    return (even / 100).toFixed(2);
  }
  return s;
}

// cells: [{img: Uint8Array, w, h, ch (1 or 3), label}], all the same size
export function grid(cv, cells, { tile = 360, cap = 30, gap = 8 } = {}) {
  const n = cells.length, colour = cells.some((c) => c.ch === 3), ch = colour ? 3 : 1;
  const tw = Math.round(tile * cells[0].w / cells[0].h);
  const cols = Math.min(n, Math.max(tw > tile ? 2 : 4, Math.ceil(Math.sqrt(n * 1.6 * tile / tw))));
  const rows = Math.ceil(n / cols), bg = 255, ink = 60, edge = 200;
  const SH = rows * (tile + cap + gap) + gap, SWd = cols * (tw + gap) + gap;
  const sheet = new cv.Mat(SH, SWd, colour ? cv.CV_8UC3 : cv.CV_8UC1, colour ? new cv.Scalar(bg, bg, bg) : new cv.Scalar(bg));
  const col = (v) => (colour ? new cv.Scalar(v, v, v) : new cv.Scalar(v));
  cells.forEach((c, k) => {
    const r = Math.floor(k / cols), q = k % cols, x = gap + q * (tw + gap), y = gap + r * (tile + cap + gap);
    let M = new cv.Mat(c.h, c.w, c.ch === 3 ? cv.CV_8UC3 : cv.CV_8UC1); M.data.set(c.img);
    if (colour && c.ch === 1) { const B = new cv.Mat(); cv.cvtColor(M, B, cv.COLOR_GRAY2BGR); M.delete(); M = B; }
    const R = new cv.Mat(); cv.resize(M, R, new cv.Size(tw, tile), 0, 0, cv.INTER_AREA);
    const roi = sheet.roi(new cv.Rect(x, y, tw, tile)); R.copyTo(roi); roi.delete(); R.delete(); M.delete();
    cv.rectangle(sheet, new cv.Point(x, y), new cv.Point(x + tw - 1, y + tile - 1), col(edge), 1, cv.LINE_8, 0);
    cv.putText(sheet, c.label, new cv.Point(x + 4, y + tile + 21), cv.FONT_HERSHEY_SIMPLEX, 0.55, col(ink), 1, cv.LINE_AA, false);
  });
  const out = { img: Uint8Array.from(sheet.data), w: SWd, h: SH, ch };
  sheet.delete();
  return out;
}

// The drawings of one shot as layers in the shot's window (size x size): the outline's ink, the
// black area's ink and the person's depth colours, each kept only in the box around the person.
export function overlayLayers(cv, recs, meta, win, size = 1080) {
  const layers = [];
  for (const r of recs) {
    const T = drawCrisp(cv, { holes: unpackMask(r.holes), S: r.S }, meta, { size, lineW: size / 360, window: win, depth: unpackDepth(r.depth) });
    if (!T) continue;
    let x0 = size, y0 = size, x1 = -1, y1 = -1;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) { const p = y * size + x; if (T.line[p] < 255 || T.silhouette[p] < 255) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } }
    if (x1 < 0) continue;
    const w = x1 - x0 + 1, h = y1 - y0 + 1, line = new Uint8Array(w * h), sil = new Uint8Array(w * h), rgb = new Uint8Array(w * h * 3);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const p = (y0 + y) * size + x0 + x, q = y * w + x;
      line[q] = 255 - T.line[p]; sil[q] = 255 - T.silhouette[p];
      rgb[3 * q] = T.depth[3 * p]; rgb[3 * q + 1] = T.depth[3 * p + 1]; rgb[3 * q + 2] = T.depth[3 * p + 2];
    }
    layers.push({ f: r.f, t: r.t, x0, y0, w, h, line, sil, rgb });
  }
  return { size, layers };
}

// Layers laid over one another, each at one opacity. 'line' and 'silhouette': ink on white paper,
// darker where the person keeps coming back. 'depth': the depth colours on black.
export class Stack {
  constructor(kind, size, opacity) {
    this.kind = kind; this.size = size; this.op = opacity;
    this.acc = kind === 'depth' ? new Float32Array(size * size * 3) : new Float32Array(size * size).fill(1);
  }
  add(L) {
    const S = this.size, op = this.op, a = this.acc, depth = this.kind === 'depth', ink = this.kind === 'line' ? L.line : L.sil;
    for (let y = 0; y < L.h; y++) for (let x = 0; x < L.w; x++) {
      const q = y * L.w + x, p = (L.y0 + y) * S + L.x0 + x;
      if (depth) { const w = op * L.sil[q] / 255; if (w) for (let k = 0; k < 3; k++) a[3 * p + k] += w * (L.rgb[3 * q + k] - a[3 * p + k]); }
      else if (ink[q]) a[p] *= 1 - op * ink[q] / 255;
    }
  }
  image() {
    const n = this.acc.length, img = new Uint8Array(n), depth = this.kind === 'depth';
    for (let p = 0; p < n; p++) img[p] = Math.round(depth ? this.acc[p] : 255 * this.acc[p]);
    return { img, w: this.size, h: this.size, ch: depth ? 3 : 1 };
  }
}
export function overlayImage(L, kind, opacity) {
  const st = new Stack(kind, L.size, opacity); for (const l of L.layers) st.add(l); return st.image();
}

// The overlap building up drawing by drawing, as a looping GIF (size px, the time in the corner).
export async function overlayGif(cv, L, kind, opacity, { size = 720, delay = 25, hold = 300, onStep } = {}) {
  const st = new Stack(kind, L.size, opacity), pics = [], n = L.layers.length, colour = kind === 'depth';
  for (let k = 0; k < n; k++) {
    st.add(L.layers[k]);
    const im = st.image(), M = new cv.Mat(L.size, L.size, colour ? cv.CV_8UC3 : cv.CV_8UC1); M.data.set(im.img);
    const R = new cv.Mat(); cv.resize(M, R, new cv.Size(size, size), 0, 0, cv.INTER_AREA);
    const ink = colour ? new cv.Scalar(200, 200, 200) : new cv.Scalar(90);
    cv.putText(R, `${fmt2(L.layers[k].t)} s`, new cv.Point(12, size - 14), cv.FONT_HERSHEY_SIMPLEX, 0.6, ink, 1, cv.LINE_AA, false);
    pics.push(Uint8Array.from(R.data)); M.delete(); R.delete();
    onStep?.(k + 1, n); await new Promise((r) => setTimeout(r, 0));
  }
  let palette, index;
  if (colour) { const t = new ColourTable(); for (const p of pics) t.add(p); t.build(); palette = t.palette; index = (p) => t.index(p); }
  else { palette = greyPalette(); index = (p) => p; }
  const frames = pics.map((p, k) => ({ idx: index(p), delay: k === n - 1 ? hold : delay }));
  return encodeGif(size, size, palette, frames);
}

// {img (gray or BGR bytes), w, h, ch} -> canvas
export function toCanvas(im, canvas = null) {
  const c = canvas || document.createElement('canvas'); c.width = im.w; c.height = im.h;
  const id = new ImageData(im.w, im.h), d = id.data;
  for (let p = 0; p < im.w * im.h; p++) {
    if (im.ch === 3) { d[4 * p] = im.img[3 * p + 2]; d[4 * p + 1] = im.img[3 * p + 1]; d[4 * p + 2] = im.img[3 * p]; }
    else d[4 * p] = d[4 * p + 1] = d[4 * p + 2] = im.img[p];
    d[4 * p + 3] = 255;
  }
  c.getContext('2d').putImageData(id, 0, 0);
  return c;
}
export function pngBlob(im) {
  const c = toCanvas(im);
  return new Promise((r) => c.toBlob(r, 'image/png'));
}
