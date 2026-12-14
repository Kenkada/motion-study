// Author: Pranjal Singh Sesodia
// gif.js - animated GIF writing: GIF89a with one 256-colour table, looping, each frame stored as
// only the rectangle that changed since the previous one (the rest is left as it was). Grey
// pictures use 256 greys, so they are exact; colour pictures get a median-cut table of 256 colours.

// LZW as the GIF format wants it (variable code size 9..12 bits, least significant bit first)
function lzw(data, out) {
  const minSize = 8, clear = 256, eoi = 257, table = new Int16Array(4096 * 256);
  let size = minSize + 1, next = eoi + 1, cur = 0, bits = 0;
  const bytes = []; // the code stream, cut into blocks of 255 below
  const emit = (code) => { cur |= code << bits; bits += size; while (bits >= 8) { bytes.push(cur & 255); cur >>>= 8; bits -= 8; } };
  emit(clear);
  let prefix = data[0];
  for (let i = 1; i < data.length; i++) {
    const k = data[i], key = prefix * 256 + k, c = table[key];
    if (c) { prefix = c; continue; }
    emit(prefix);
    if (next === 4096) { emit(clear); table.fill(0); size = minSize + 1; next = eoi + 1; }
    else { if (next >= 1 << size) size++; table[key] = next++; }
    prefix = k;
  }
  emit(prefix); emit(eoi);
  if (bits > 0) bytes.push(cur & 255);
  out.push(minSize);
  for (let o = 0; o < bytes.length; o += 255) { const n = Math.min(255, bytes.length - o); out.push(n); for (let q = 0; q < n; q++) out.push(bytes[o + q]); }
  out.push(0);
}

const u16 = (out, v) => out.push(v & 255, (v >> 8) & 255);

// frames: [{idx: Uint8Array w*h palette indices, delay (1/100 s)}], palette: 768 bytes RGB
export function encodeGif(w, h, palette, frames) {
  const parts = [], head = [];
  for (const ch of 'GIF89a') head.push(ch.charCodeAt(0));
  u16(head, w); u16(head, h); head.push(0xf7, 0, 0);
  for (let k = 0; k < 768; k++) head.push(palette[k] ?? 0);
  head.push(0x21, 0xff, 0x0b); for (const ch of 'NETSCAPE2.0') head.push(ch.charCodeAt(0));
  head.push(3, 1, 0, 0, 0); // loop for ever
  parts.push(Uint8Array.from(head));
  let prev = null;
  for (const fr of frames) {
    let x0 = 0, y0 = 0, x1 = w - 1, y1 = h - 1;
    if (prev) { // the box of what changed
      x0 = w; y0 = h; x1 = -1; y1 = -1;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (fr.idx[y * w + x] !== prev[y * w + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      if (x1 < 0) { x0 = y0 = x1 = y1 = 0; }
    }
    const rw = x1 - x0 + 1, rh = y1 - y0 + 1, sub = new Uint8Array(rw * rh);
    for (let y = 0; y < rh; y++) sub.set(fr.idx.subarray((y0 + y) * w + x0, (y0 + y) * w + x0 + rw), y * rw);
    const out = [0x21, 0xf9, 4, 1 << 2]; u16(out, fr.delay); out.push(0, 0); // keep the previous picture under this one
    out.push(0x2c); u16(out, x0); u16(out, y0); u16(out, rw); u16(out, rh); out.push(0);
    lzw(sub, out);
    parts.push(Uint8Array.from(out));
    prev = fr.idx;
  }
  parts.push(Uint8Array.of(0x3b));
  return new Blob(parts, { type: 'image/gif' });
}

export const greyPalette = () => { const p = new Uint8Array(768); for (let i = 0; i < 256; i++) p[3 * i] = p[3 * i + 1] = p[3 * i + 2] = i; return p; };

// 256 colours for a set of BGR pictures: median cut over a 5-bit-per-channel histogram
export class ColourTable {
  constructor() { this.n = new Float64Array(32768); this.s = new Float64Array(32768 * 3); }
  static key(b, g, r) { return ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3); }
  add(bgr) {
    const { n, s } = this;
    for (let p = 0; p < bgr.length; p += 3) { const k = ColourTable.key(bgr[p], bgr[p + 1], bgr[p + 2]); n[k]++; s[3 * k] += bgr[p + 2]; s[3 * k + 1] += bgr[p + 1]; s[3 * k + 2] += bgr[p]; }
  }
  build(size = 256) {
    const { n, s } = this, keys = [];
    for (let k = 0; k < 32768; k++) if (n[k]) keys.push(k);
    const ch = (k, c) => (c === 0 ? k >> 10 : c === 1 ? (k >> 5) & 31 : k & 31); // r, g, b of a bin
    const boxes = [{ a: 0, b: keys.length }];
    const stats = (bx) => {
      let cnt = 0, best = -1, bc = 0;
      for (let c = 0; c < 3; c++) {
        let lo = 31, hi = 0; for (let q = bx.a; q < bx.b; q++) { const v = ch(keys[q], c); if (v < lo) lo = v; if (v > hi) hi = v; }
        if (hi - lo > best) { best = hi - lo; bc = c; }
      }
      for (let q = bx.a; q < bx.b; q++) cnt += n[keys[q]];
      bx.range = best; bx.c = bc; bx.cnt = cnt;
    };
    stats(boxes[0]);
    while (boxes.length < size) {
      let pick = null, score = 0;
      for (const bx of boxes) if (bx.b - bx.a > 1 && bx.range > 0) { const sc = bx.range * Math.sqrt(bx.cnt); if (sc > score) { score = sc; pick = bx; } }
      if (!pick) break;
      const c = pick.c, part = keys.slice(pick.a, pick.b).sort((x, y) => ch(x, c) - ch(y, c));
      keys.splice(pick.a, part.length, ...part);
      let half = pick.cnt / 2, acc = 0, m = pick.a;
      while (m < pick.b - 1 && acc + n[keys[m]] <= half) { acc += n[keys[m]]; m++; }
      if (m === pick.a) m++;
      const nb = { a: m, b: pick.b }; pick.b = m; stats(pick); stats(nb); boxes.push(nb);
    }
    const pal = new Uint8Array(768), cols = [];
    boxes.forEach((bx, i) => {
      let c = 0, r = 0, g = 0, b = 0; for (let q = bx.a; q < bx.b; q++) { const k = keys[q]; c += n[k]; r += s[3 * k]; g += s[3 * k + 1]; b += s[3 * k + 2]; }
      const col = [Math.round(r / c), Math.round(g / c), Math.round(b / c)]; cols.push(col); pal.set(col, 3 * i);
    });
    const map = new Int16Array(32768).fill(-1);
    for (const k of keys) { // nearest table colour to the bin's own average
      const r = s[3 * k] / n[k], g = s[3 * k + 1] / n[k], b = s[3 * k + 2] / n[k];
      let bi = 0, bd = Infinity; cols.forEach((q, i) => { const d = (q[0] - r) ** 2 + (q[1] - g) ** 2 + (q[2] - b) ** 2; if (d < bd) { bd = d; bi = i; } });
      map[k] = bi;
    }
    this.palette = pal; this.map = map;
    return this;
  }
  index(bgr) {
    const out = new Uint8Array(bgr.length / 3), map = this.map;
    for (let p = 0; p < out.length; p++) out[p] = map[ColourTable.key(bgr[3 * p], bgr[3 * p + 1], bgr[3 * p + 2])];
    return out;
  }
}
