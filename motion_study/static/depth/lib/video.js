// Author: Pranjal Singh Sesodia
// video.js - reads a video's frames exactly as the desktop version (OpenCV + FFmpeg) does:
// same frames, same numbering, same rotation, and the same YUV -> BGR arithmetic, so every
// pixel value is identical. MP4/MOV files are read with a small built-in MP4 reader and decoded
// with the browser's video decoder (WebCodecs); other files fall back to seeking a <video>.

// ---------------------------------------------------------------- MP4 reader
class Reader {
  constructor(buf, off = 0) { this.d = new DataView(buf.buffer, buf.byteOffset, buf.byteLength); this.p = off; }
  u8() { return this.d.getUint8(this.p++); }
  u16() { const v = this.d.getUint16(this.p); this.p += 2; return v; }
  u32() { const v = this.d.getUint32(this.p); this.p += 4; return v; }
  i32() { const v = this.d.getInt32(this.p); this.p += 4; return v; }
  u64() { const h = this.u32(), l = this.u32(); return h * 4294967296 + l; }
  i64() { const h = this.i32(), l = this.u32(); return h * 4294967296 + l; }
  str(n) { let s = ''; for (let k = 0; k < n; k++) s += String.fromCharCode(this.u8()); return s; }
}
function* boxes(buf, start, end) {
  const d = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let p = start;
  while (p + 8 <= end) {
    let size = d.getUint32(p); const type = String.fromCharCode(d.getUint8(p + 4), d.getUint8(p + 5), d.getUint8(p + 6), d.getUint8(p + 7));
    let hdr = 8;
    if (size === 1) { size = d.getUint32(p + 8) * 4294967296 + d.getUint32(p + 12); hdr = 16; } else if (size === 0) size = end - p;
    if (size < hdr || p + size > end) return;
    yield { type, start: p, body: p + hdr, end: p + size };
    p += size;
  }
}
const child = (buf, b, type) => { for (const c of boxes(buf, b.body, b.end)) if (c.type === type) return c; return null; };
const path = (buf, b, ...types) => { for (const t of types) { if (!b) return null; b = child(buf, b, t); } return b; };

async function readMoov(file) {
  let p = 0;
  while (p + 8 <= file.size) {
    const h = new Uint8Array(await file.slice(p, p + 16).arrayBuffer()), d = new DataView(h.buffer);
    let size = d.getUint32(0); const type = String.fromCharCode(h[4], h[5], h[6], h[7]);
    if (size === 1) size = d.getUint32(8) * 4294967296 + d.getUint32(12); else if (size === 0) size = file.size - p;
    if (size < 8) return null;
    if (type === 'moov') return new Uint8Array(await file.slice(p, p + size).arrayBuffer());
    p += size;
  }
  return null;
}

function hex2(v) { return v.toString(16).padStart(2, '0'); }
function avcCodec(c) { return 'avc1.' + hex2(c[1]) + hex2(c[2]) + hex2(c[3]); }
function hevcCodec(c) {
  const r = new Reader(c, 1), b = r.u8(), space = b >> 6, tier = (b >> 5) & 1, prof = b & 31;
  let compat = r.u32(), rev = 0; for (let k = 0; k < 32; k++) { rev = (rev << 1) | (compat & 1); compat >>>= 1; }
  const cons = []; for (let k = 0; k < 6; k++) cons.push(r.u8()); const level = r.u8();
  while (cons.length && cons[cons.length - 1] === 0) cons.pop();
  return ['hvc1', ['', 'A', 'B', 'C'][space] + prof, (rev >>> 0).toString(16), (tier ? 'H' : 'L') + level, ...cons.map((x) => x.toString(16))].join('.');
}
function vp9Codec(c) { const r = new Reader(c, 4); const prof = r.u8(), lvl = r.u8(), bd = r.u8() >> 4; return `vp09.${String(prof).padStart(2, '0')}.${String(lvl).padStart(2, '0')}.${String(bd).padStart(2, '0')}`; }
function av1Codec(c) {
  const b1 = c[1], b2 = c[2], prof = b1 >> 5, lvl = b1 & 31, tier = b2 >> 7, hi = (b2 >> 6) & 1, twelve = (b2 >> 5) & 1;
  return `av01.${prof}.${String(lvl).padStart(2, '0')}${tier ? 'H' : 'M'}.${hi ? (twelve ? '12' : '10') : '08'}`;
}

function parseTrack(moov, trak, movieTs) {
  const hdlr = path(moov, trak, 'mdia', 'hdlr');
  if (!hdlr || new Reader(moov, hdlr.body + 8).str(4) !== 'vide') return null;
  const tk = path(moov, trak, 'tkhd'); let r = new Reader(moov, tk.body); const tv = r.u8(); r.p += 3; r.p += tv === 1 ? 32 : 20; r.p += 16;
  const mat = []; for (let k = 0; k < 9; k++) mat.push(r.i32());
  const mdhd = path(moov, trak, 'mdia', 'mdhd'); r = new Reader(moov, mdhd.body); const mv = r.u8(); r.p += 3; r.p += mv === 1 ? 16 : 8; const ts = r.u32();
  const stbl = path(moov, trak, 'mdia', 'minf', 'stbl');
  const stsd = child(moov, stbl, 'stsd'); const ent = [...boxes(moov, stsd.body + 8, stsd.end)][0];
  if (!ent) return null;
  r = new Reader(moov, ent.body + 24); const cw = r.u16(), ch = r.u16();
  let codec = null, desc = null, fullRangeTag = null;
  for (const c of boxes(moov, ent.body + 78, ent.end)) {
    const body = moov.slice(c.body, c.end);
    if (c.type === 'avcC') { codec = avcCodec(body); desc = body; }
    else if (c.type === 'hvcC') { codec = hevcCodec(body); desc = body; }
    else if (c.type === 'vpcC') codec = vp9Codec(body);
    else if (c.type === 'av1C') { codec = av1Codec(body); desc = body; }
    else if (c.type === 'colr' && new Reader(body).str(4) === 'nclx') fullRangeTag = !!(body[10] & 0x80);
  }
  // sample table
  const tbl = (t) => child(moov, stbl, t);
  const n = (() => { const b = tbl('stsz'); r = new Reader(moov, b.body + 4); r.u32(); return r.u32(); })();
  const size = new Uint32Array(n); { const b = tbl('stsz'); r = new Reader(moov, b.body + 4); const fixed = r.u32(); r.u32(); for (let k = 0; k < n; k++) size[k] = fixed || r.u32(); }
  const dts = new Float64Array(n), dur = new Float64Array(n); const stts = [];
  { const b = tbl('stts'); r = new Reader(moov, b.body + 4); const e = r.u32(); let k = 0, t = 0;
    for (let q = 0; q < e; q++) { const c = r.u32(), d = r.u32(); stts.push([c, d]); for (let j = 0; j < c && k < n; j++, k++) { dts[k] = t; dur[k] = d; t += d; } } }
  const cts = Float64Array.from(dts);
  { const b = tbl('ctts'); if (b) { r = new Reader(moov, b.body); const v = r.u8(); r.p += 3; const e = r.u32(); let k = 0;
    for (let q = 0; q < e; q++) { const c = r.u32(), o = v === 1 ? r.i32() : r.u32(); for (let j = 0; j < c && k < n; j++, k++) cts[k] = dts[k] + o; } } }
  const key = new Uint8Array(n);
  { const b = tbl('stss'); if (b) { r = new Reader(moov, b.body + 4); const e = r.u32(); for (let q = 0; q < e; q++) { const s = r.u32() - 1; if (s < n) key[s] = 1; } } else key.fill(1); }
  const off = new Float64Array(n);
  { const co = tbl('stco') || tbl('co64'), big = co.type === 'co64'; r = new Reader(moov, co.body + 4); const nc = r.u32(); const chunks = []; for (let q = 0; q < nc; q++) chunks.push(big ? r.u64() : r.u32());
    const b = tbl('stsc'); r = new Reader(moov, b.body + 4); const e = r.u32(); const sc = []; for (let q = 0; q < e; q++) sc.push([r.u32(), r.u32(), r.u32()]);
    let k = 0;
    for (let q = 0; q < sc.length; q++) {
      const first = sc[q][0] - 1, last = q + 1 < sc.length ? sc[q + 1][0] - 1 : nc;
      for (let c = first; c < last && k < n; c++) { let o = chunks[c]; for (let j = 0; j < sc[q][1] && k < n; j++, k++) { off[k] = o; o += size[k]; } }
    } }
  // edit list: frames shown before the edit's start are dropped, as FFmpeg does
  let start = 0, stop = Infinity;
  const elst = path(moov, trak, 'edts', 'elst');
  if (elst) { r = new Reader(moov, elst.body); const v = r.u8(); r.p += 3; const e = r.u32(); let empty = 0;
    for (let q = 0; q < e; q++) { const sd = v === 1 ? r.u64() : r.u32(), mt = v === 1 ? r.i64() : r.i32(); r.p += 4;
      if (mt === -1) { empty += sd; continue; } start = mt; if (sd > 0 && movieTs) stop = mt + sd * ts / movieTs; break; } }
  // frame rate as FFmpeg's mov reader computes avg_frame_rate (OpenCV's CAP_PROP_FPS)
  let fd = 0, fn = 0; stts.forEach(([c, d], q) => { if (q + 1 === stts.length && q && c === 1 && n > 100 && d > 10 * stts[q - 1][1]) return; fd += c * d; fn += c; });
  return { codec, desc, cw, ch, ts, n, size, off, cts, dts, dur, key, mat, start, stop, fps: fd ? ts * fn / fd : 30, fullRangeTag };
}

export async function probeMp4(file) {
  const moov = await readMoov(file); if (!moov) return null;
  const top = [...boxes(moov, 0, moov.length)][0]; let movieTs = 0;
  const mvhd = child(moov, top, 'mvhd'); if (mvhd) { const r = new Reader(moov, mvhd.body); const v = r.u8(); r.p += 3; r.p += v === 1 ? 16 : 8; movieTs = r.u32(); }
  for (const b of boxes(moov, top.body, top.end)) if (b.type === 'trak') { const t = parseTrack(moov, b, movieTs); if (t && t.codec) return t; }
  return null;
}

// ---------------------------------------------------------------- YUV -> BGR, as OpenCV does
// OpenCV converts with FFmpeg's swscale (x86 SIMD path, BT.601 matrix whatever the colour tags
// say). Its integer arithmetic, measured on all 16.7 million colours and many frame sizes:
//   y = ((Y*8 - 128) * 9539) >> 16, chroma c = C*8 - 1024 (nearest chroma sample),
//   R = y + (v*13075 >> 16), G = y + (u*-3209 >> 16) + (v*-6660 >> 16), B = y + (u*16525 >> 16)
// Full-range video (a flag in the H.264 stream) uses its own constants.
const TAB = {};
function tables(full) {
  const k = full ? 'f' : 'l';
  if (TAB[k]) return TAB[k];
  const C = full ? FULL : LIMITED;
  const y = new Int32Array(256), rv = new Int32Array(256), gu = new Int32Array(256), gv = new Int32Array(256), bu = new Int32Array(256);
  for (let i = 0; i < 256; i++) {
    y[i] = ((i * 8 - C.yo) * C.yc) >> 16; const c = i * 8 - 1024;
    rv[i] = (c * C.rv) >> 16; gu[i] = (c * C.gu) >> 16; gv[i] = (c * C.gv) >> 16; bu[i] = (c * C.bu) >> 16;
  }
  return (TAB[k] = { y, rv, gu, gv, bu });
}
const LIMITED = { yo: 128, yc: 9539, rv: 13075, gu: -3209, gv: -6660, bu: 16525 };
const FULL = { yo: 0, yc: 8192, rv: 11485, gu: -2820, gv: -5851, bu: 14516 }; // measured: luma passes through unchanged

// planes: {y, u, v (or uv interleaved), ys, us, nv12}. Values are whole numbers, so the clamped
// array's store (clamp to 0..255) gives exactly OpenCV's saturation.
export function yuvToBgr(pl, W, H, full, out) {
  const T = tables(full), o = new Uint8ClampedArray((out || new Uint8Array(W * H * 3)).buffer);
  const ty = T.y, tbu = T.bu, tgu = T.gu, tgv = T.gv, trv = T.rv, py = pl.y, nv = pl.nv12;
  for (let r = 0; r < H; r++) {
    const yo = r * pl.ys, co = (r >> 1) * pl.us;
    let q = r * W * 3;
    for (let x = 0; x < W; x += 2) {
      let U, V;
      if (nv) { U = pl.uv[co + x]; V = pl.uv[co + x + 1]; } else { U = pl.u[co + (x >> 1)]; V = pl.v[co + (x >> 1)]; }
      const cb = tbu[U], cg = tgu[U] + tgv[V], cr = trv[V];
      let Y = ty[py[yo + x]];
      o[q] = Y + cb; o[q + 1] = Y + cg; o[q + 2] = Y + cr; q += 3;
      if (x + 1 < W) { Y = ty[py[yo + x + 1]]; o[q] = Y + cb; o[q + 1] = Y + cg; o[q + 2] = Y + cr; q += 3; }
    }
  }
  return new Uint8Array(o.buffer);
}

// cv::rotate of a BGR image (OpenCV turns phone videos upright the same way)
function rotateBgr(src, W, H, angle) {
  if (!angle) return src;
  const out = new Uint8Array(src.length);
  if (angle === 180) { for (let p = 0, q = (W * H - 1) * 3; p < W * H * 3; p += 3, q -= 3) { out[q] = src[p]; out[q + 1] = src[p + 1]; out[q + 2] = src[p + 2]; } return out; }
  // 90: clockwise -> new size H x W; out(r', c') = src(H-1-c', r') ; 270: counter-clockwise
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = (y * W + x) * 3; let r2, c2;
    if (angle === 90) { r2 = x; c2 = H - 1 - y; } else { r2 = W - 1 - x; c2 = y; }
    const q = (r2 * H + c2) * 3; out[q] = src[p]; out[q + 1] = src[p + 1]; out[q + 2] = src[p + 2];
  }
  return out;
}

async function framePlanes(frame) {
  const fmt = frame.format;
  // frames that stay on the graphics card (format null: 10-bit HEVC and others) and formats other
  // than 8-bit 4:2:0 have no planes to read here; they go through the approximate path
  if (fmt !== 'NV12' && fmt !== 'I420' && fmt !== 'I420A') return null;
  const buf = new Uint8Array(frame.allocationSize()), lay = await frame.copyTo(buf);
  const W = frame.visibleRect ? frame.visibleRect.width : frame.displayWidth, H = frame.visibleRect ? frame.visibleRect.height : frame.displayHeight;
  if (fmt === 'NV12') return { W, H, pl: { y: buf.subarray(lay[0].offset), ys: lay[0].stride, uv: buf.subarray(lay[1].offset), us: lay[1].stride, nv12: true } };
  if (fmt === 'I420' || fmt === 'I420A') return { W, H, pl: { y: buf.subarray(lay[0].offset), ys: lay[0].stride, u: buf.subarray(lay[1].offset), v: buf.subarray(lay[2].offset), us: lay[1].stride } };
  return { W, H, pl: { y: buf.subarray(lay[0].offset), ys: lay[0].stride, u: buf.subarray(lay[1].offset), v: buf.subarray(lay[2].offset), us: lay[1].stride } };
}
let copyRgba = true; // VideoFrame.copyTo can convert to RGBA itself (recent Chrome); else draw on a canvas
let pad = null;
async function frameBgrApprox(frame, W, H) {
  let d = null; const r = frame.visibleRect;
  if (copyRgba && r && r.width === W && r.height === H) {
    try {
      const o = { format: 'RGBA', colorSpace: 'srgb' }, size = frame.allocationSize(o);
      if (size !== W * H * 4) throw new Error('unexpected size');
      d = new Uint8Array(size); await frame.copyTo(d, o);
    } catch { copyRgba = false; d = null; }
  }
  if (!d) {
    if (!pad || pad.canvas.width !== W || pad.canvas.height !== H) pad = new OffscreenCanvas(W, H).getContext('2d', { willReadFrequently: true });
    pad.drawImage(frame, 0, 0, W, H); d = pad.getImageData(0, 0, W, H).data;
  }
  const o = new Uint8Array(W * H * 3);
  for (let p = 0, q = 0; p < d.length; p += 4) { o[q++] = d[p + 2]; o[q++] = d[p + 1]; o[q++] = d[p]; }
  return o;
}

// The desktop version ignores a video's colour tags and always converts with the BT.601 matrix.
// For frames the browser has to convert itself, the tags inside the decoder settings (the SPS's
// colour_primaries, transfer_characteristics, matrix_coeffs) are set to BT.709, sRGB, BT.601: the
// browser then applies that same matrix and nothing else (no HDR tone mapping). Returns null if
// the settings hold no tags. The bits looked for: signal type present, format "unspecified",
// any range, colour description present, then three bytes with valid values.
const PRIM = new Set([1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22]), XFER = new Set([1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]), MAT = new Set([1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
function neutralTags(desc) {
  const bit = (p) => (desc[p >> 3] >> (7 - (p & 7))) & 1, byte = (p) => { let v = 0; for (let k = 0; k < 8; k++) v = (v << 1) | bit(p + k); return v; };
  const hits = [];
  for (let p = 8 * 8; p + 30 <= desc.length * 8; p++) {
    if (bit(p) && bit(p + 1) && !bit(p + 2) && bit(p + 3) && bit(p + 5) && PRIM.has(byte(p + 6)) && XFER.has(byte(p + 14)) && MAT.has(byte(p + 22))) hits.push(p + 6);
  }
  if (hits.length !== 1) return null; // none, or not certain which: leave the settings alone
  const out = desc.slice();
  [1, 13, 6].forEach((v, k) => { for (let j = 0; j < 8; j++) { const p = hits[0] + k * 8 + j, m = 1 << (7 - (p & 7)); if ((v >> (7 - j)) & 1) out[p >> 3] |= m; else out[p >> 3] &= ~m; } });
  return out;
}

// ---------------------------------------------------------------- the video
const APPROX = 'this video\'s colours are converted by the browser';
export class Video {
  static async open(file) {
    const v = new Video(); v.file = file; v.name = file.name; v.exact = true; v.notes = [];
    const t = await probeMp4(file).catch(() => null);
    if (t && 'VideoDecoder' in self) {
      const cfg = { codec: t.codec, codedWidth: t.cw, codedHeight: t.ch };
      if (t.desc) cfg.description = t.desc;
      // The processor's decoder comes first: its frames can always be read exactly. The graphics
      // card's decoder (the only one for HEVC) may keep its frames to itself; see neutralTags.
      const hevc = /^hvc1|^hev1/.test(t.codec), flat = hevc && t.desc ? neutralTags(t.desc) : null;
      const tries = [{ ...cfg, hardwareAcceleration: 'prefer-software' }];
      if (hevc) tries.push({ ...cfg, ...(flat ? { description: flat } : {}), colorSpace: { primaries: 'bt709', transfer: 'iec61966-2-1', matrix: 'smpte170m', fullRange: false } });
      tries.push({ ...cfg, hardwareAcceleration: 'no-preference' });
      const cfgs = [];
      for (const c of tries) { try { if ((await VideoDecoder.isConfigSupported(c)).supported) cfgs.push(c); } catch { /* not supported */ } }
      if (cfgs.length) { v.mode = 'webcodecs'; v.t = t; v.cfgs = cfgs; v.cfg = cfgs[0]; v.initFromTrack(); return v; }
      v.notes.push('this browser cannot decode ' + t.codec + ' directly');
    }
    await v.initElement(); return v;
  }
  initFromTrack() {
    const t = this.t;
    // presentation order (OpenCV numbers frames in the order they are shown); edit list applied
    const order = [...Array(t.n).keys()].filter((k) => t.cts[k] >= t.start && t.cts[k] < t.stop).sort((a, b) => t.cts[a] - t.cts[b] || a - b);
    this.pres = Int32Array.from(order);                // frame number -> sample (decode order)
    this.pos = new Int32Array(t.n).fill(-1); order.forEach((s, f) => { this.pos[s] = f; });
    this.N = order.length; this.fps = t.fps;
    const theta = Math.atan2(t.mat[1] / 65536, t.mat[0] / 65536) * 180 / Math.PI;
    this.rot = ((Math.round(theta) % 360) + 360) % 360; if (![0, 90, 180, 270].includes(this.rot)) this.rot = 0;
    this.srcW = t.cw; this.srcH = t.ch; this.W = this.rot % 180 ? t.ch : t.cw; this.H = this.rot % 180 ? t.cw : t.ch;
    this.duration = this.N / this.fps;
    this.isHevc = /^hvc1|^hev1/.test(t.codec);
  }
  async initElement() {
    this.mode = 'element'; this.exact = false; this.notes.push('frame timing estimated (not an MP4/MOV file)');
    const el = Object.assign(document.createElement('video'), { muted: true, playsInline: true, preload: 'auto' });
    el.src = URL.createObjectURL(this.file); this.el = el;
    await new Promise((res, rej) => { el.onloadedmetadata = res; el.onerror = () => rej(new Error('the browser cannot open this video')); });
    this.W = el.videoWidth; this.H = el.videoHeight; this.srcW = this.W; this.srcH = this.H; this.rot = 0;
    this.fps = await estimateFps(el); this.duration = el.duration; this.N = Math.max(1, Math.floor(el.duration * this.fps + 1e-6));
  }
  async toBgr(frame) {
    const p = await framePlanes(frame);
    if (!p) { this.exact = false; if (!this.notes.includes(APPROX)) this.notes.push(APPROX); return rotateBgr(await frameBgrApprox(frame, this.srcW, this.srcH), this.srcW, this.srcH, this.rot); }
    // full range only through the H.264 pixel format (HEVC frames are converted as limited range)
    const full = !!(frame.colorSpace && frame.colorSpace.fullRange) && !this.isHevc;
    return rotateBgr(yuvToBgr(p.pl, p.W, p.H, full), p.W, p.H, this.rot);
  }

  // Frames `want` (sorted frame numbers), in order: yields {f, bgr (W*H*3, BGR)}.
  async *read(want) {
    want = [...new Set(want)].filter((f) => f >= 0 && f < this.N).sort((a, b) => a - b);
    if (this.mode === 'element') { for (const f of want) yield { f, bgr: await this.elementFrame(f) }; return; }
    yield* this.decodeFrames(want);
  }
  async *all() { yield* this.read([...Array(this.N).keys()]); }

  // If a decoder fails part-way, the next one that supports the video carries on from there.
  async *decodeFrames(want) {
    let left = want;
    for (;;) {
      const done = new Set(); let err = null;
      const it = this.decodeWith(left);
      try {
        for (;;) {
          let r; try { r = await it.next(); } catch (e) { err = e; break; }
          if (r.done) return;
          done.add(r.value.f); yield r.value;
        }
      } finally { if (!err) await it.return(); }
      const next = this.cfgs[this.cfgs.indexOf(this.cfg) + 1]; if (!next) throw err;
      console.warn('video decoder failed, trying the next one', err);
      this.cfg = next; left = left.filter((f) => !done.has(f));
    }
  }
  async *decodeWith(want) {
    const t = this.t, wanted = new Set(want), self = this;
    const keyBefore = (s) => { while (s > 0 && !t.key[s]) s--; return s; };
    // samples to decode, as runs [keyframe .. last wanted sample] in decode order; a frame's
    // references always come before it in decode order, so decoding a run and flushing gives it
    const runs = [];
    for (const f of want) {
      const s = this.pres[f], k = keyBefore(s), cur = runs[runs.length - 1];
      if (cur && k <= cur[1] + 1) cur[1] = Math.max(cur[1], s); else runs.push([k, s]);
    }
    const ready = []; let wake = null, failed = null;
    const poke = () => { if (wake) { const w = wake; wake = null; w(); } };
    const dec = new VideoDecoder({
      output: (fr) => { if (wanted.has(fr.timestamp)) ready.push(fr); else fr.close(); poke(); },
      error: (e) => { failed = e; poke(); },
    });
    async function* take() {
      ready.sort((x, y) => x.timestamp - y.timestamp);
      while (ready.length) {
        const fr = ready.shift(), f = fr.timestamp;
        let bgr; try { bgr = await self.toBgr(fr); } finally { fr.close(); }
        yield { f, bgr };
      }
    }
    try {
      for (const [a, b] of runs) {
        dec.configure(this.cfg);
        for (let s = a; s <= b; s++) {
          if (failed) throw failed;
          const data = new Uint8Array(await this.file.slice(t.off[s], t.off[s] + t.size[s]).arrayBuffer());
          const f = this.pos[s];
          dec.decode(new EncodedVideoChunk({ type: t.key[s] ? 'key' : 'delta', timestamp: f >= 0 ? f : -1 - s, data }));
          while (dec.decodeQueueSize > 4 && !failed) await new Promise((r) => { wake = r; setTimeout(poke, 30); });
          yield* take();
        }
        await dec.flush();
        if (failed) throw failed;
        yield* take();
        dec.reset();
      }
    } finally {
      for (const fr of ready) fr.close();
      if (dec.state !== 'closed') dec.close();
    }
  }

  async elementFrame(f) {
    const el = this.el, t = Math.min(this.duration - 1e-3, (f + 0.5) / this.fps);
    await new Promise((res) => { el.onseeked = res; el.currentTime = t; });
    const fr = new VideoFrame(el, { timestamp: f });
    try { return await this.toBgr(fr); } finally { fr.close(); }
  }
}

async function estimateFps(v) {
  if (!('requestVideoFrameCallback' in v)) return 30;
  const times = [];
  const done = new Promise((res) => {
    const step = (_, m) => { times.push(m.mediaTime); if (times.length < 14) v.requestVideoFrameCallback(step); else res(); };
    v.requestVideoFrameCallback(step); setTimeout(res, 2500);
  });
  try { await v.play(); await done; } catch { /* autoplay blocked */ }
  v.pause();
  const d = []; for (let k = 1; k < times.length; k++) if (times[k] > times[k - 1]) d.push(times[k] - times[k - 1]);
  if (d.length < 4) return 30;
  d.sort((a, b) => a - b); const fps = 1 / d[Math.floor(d.length / 4)];
  return [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60].find((x) => Math.abs(x - fps) / x < 0.03) || Math.round(fps * 100) / 100;
}
