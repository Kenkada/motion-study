// Author: Pranjal Singh Sesodia
// sheets.js - the grids of figure_sketch._grid (all drawings on one sheet, in time order, captioned
// with time and frame, drawn with OpenCV's own text), the overlay of every depth image, and PNGs.

import { depthColour, unpackMask, unpackDepth } from './figure.js';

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

// Every depth image (the person only) laid over one another at one opacity, on black, in the
// shot's window; where the person keeps coming back builds up brighter.
export function overlay(cv, recs, meta, win, opacity, size = 1080) {
  const { W, H } = meta, [x0f, y0f, sidef] = win, x0 = Math.trunc(x0f), y0 = Math.trunc(y0f), side = Math.trunc(sidef);
  const acc = new Float32Array(size * size * 3);
  const crop = (src, ch) => { // window of a full-size image, INTER_AREA to size (as draw_crisp crops)
    const type = ch === 3 ? cv.CV_8UC3 : cv.CV_8UC1, win_ = cv.Mat.zeros(side, side, type), wd = win_.data;
    const xa = Math.max(0, x0), xb = Math.min(W, x0 + side), ya = Math.max(0, y0), yb = Math.min(H, y0 + side);
    for (let y = ya; y < yb; y++) { const so = (y * W + xa) * ch; wd.set(src.subarray(so, so + (xb - xa) * ch), ((y - y0) * side + (xa - x0)) * ch); }
    const O = new cv.Mat(); cv.resize(win_, O, new cv.Size(size, size), 0, 0, cv.INTER_AREA);
    const o = Uint8Array.from(O.data); win_.delete(); O.delete(); return o;
  };
  for (const r of recs) {
    const m = unpackMask(r.holes), col = depthColour(cv, unpackDepth(r.depth), m, H, W);
    const m255 = new Uint8Array(m.length); for (let p = 0; p < m.length; p++) m255[p] = m[p] * 255;
    const c = crop(col, 3), a = crop(m255, 1);
    for (let p = 0; p < size * size; p++) {
      const w = opacity * a[p] / 255; if (!w) continue;
      for (let k = 0; k < 3; k++) acc[3 * p + k] += w * (c[3 * p + k] - acc[3 * p + k]);
    }
  }
  const img = new Uint8Array(size * size * 3); for (let p = 0; p < img.length; p++) img[p] = Math.round(acc[p]);
  return { img, w: size, h: size, ch: 3 };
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
