// Author: Pranjal Singh Sesodia
// change.js - how much the person's figure changed between two drawn frames (the timeline).
// Not just area(i) - area(i-1): an arm swinging from left to right keeps the area and would show
// 0 %. Changed = pixels covered in only one of the two frames, plus pixels covered in both whose
// depth (relative to the person's own middle) moved towards or away from the camera. Changes
// within a couple of pixels of the other frame's outline are the outline wobbling and are left out.
// change % = changed pixels / pixels covered in either frame. Measured at half resolution.

function median(depth, m) {
  const h = new Uint32Array(256); let n = 0;
  for (let k = 0; k < m.length; k++) if (m[k]) { h[depth[k]]++; n++; }
  if (!n) return 0.5;
  let c = 0; const mid = n >> 1; for (let v = 0; v < 256; v++) { c += h[v]; if (c > mid) return v / 255; }
  return 1;
}
function dilate(m, W, H, r) { // square, separable
  const t = new Uint8Array(m.length), o = new Uint8Array(m.length);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let q = Math.max(0, x - r); q <= Math.min(W - 1, x + r) && !v; q++) v = m[y * W + q]; t[y * W + x] = v; }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let q = Math.max(0, y - r); q <= Math.min(H - 1, y + r) && !v; q++) v = t[q * W + x]; o[y * W + x] = v; }
  return o;
}
// a, b: {mask960, depth960, W960, H960}
export function changeBetween(a, b) {
  if (!a || !b || !a.mask960 || !b.mask960) return null;
  const W = b.W960, H = b.H960, ma = median(a.depth960, a.mask960), mb = median(b.depth960, b.mask960);
  const r = Math.max(1, Math.round(W / 320)), da = dilate(a.mask960, W, H, r), db = dilate(b.mask960, W, H, r);
  let uni = 0, gained = 0, lost = 0, moved = 0, areaA = 0, areaB = 0;
  for (let k = 0; k < a.mask960.length; k++) {
    const p = a.mask960[k], q = b.mask960[k]; areaA += p; areaB += q;
    if (!p && !q) continue; uni++;
    if (q && !p) { if (!da[k]) gained++; } else if (p && !q) { if (!db[k]) lost++; }
    else if (Math.abs((b.depth960[k] / 255 - mb) - (a.depth960[k] / 255 - ma)) > 0.08) moved++;
  }
  const pc = (v) => (uni ? 100 * v / uni : 0);
  return { change: pc(gained + lost + moved), gained: pc(gained), lost: pc(lost), depthMoved: pc(moved),
           areaChange: areaA ? 100 * (areaB - areaA) / areaA : 0, areaPct: 100 * areaB / (W * H) };
}
export function areaPct(rec) { let s = 0; for (const v of rec.mask960) s += v; return 100 * s / (rec.W960 * rec.H960); }
