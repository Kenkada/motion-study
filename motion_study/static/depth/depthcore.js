// Author: Pranjal Singh Sesodia
// depthcore.js - relative depth of one person from a single camera, in the browser.
// Depth Anything V2 Small (Apache 2.0) through transformers.js; the person's outline comes from
// the MediaPipe tracking in ../engine.js. Everything runs locally: nothing is uploaded.

export const TFJS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';
export const DEPTH_MODEL = 'onnx-community/depth-anything-v2-small';

// inferno colour table (same as the server version, OpenCV COLORMAP_INFERNO): near = yellow, far = dark
const HEX = '00000401000501010601010802010a02020c02020e03021004031204031405041706041907051b08051d09061f0a07220b07240c08260d08290e092b10092d110a30120a32140b34150b37160b39180c3c190c3e1b0c411c0c431e0c451f0c48210c4a230c4c240c4f260c51280b53290b552b0b572d0b592f0a5b310a5c320a5e340a5f3609613809623909633b09643d09653e0966400a67420a68440a68450a69470b6a490b6a4a0c6b4c0c6b4d0d6c4f0d6c510e6c520e6d540f6d550f6d57106e59106e5a116e5c126e5d126e5f136e61136e62146e64156e65156e67166e69166e6a176e6c186e6d186e6f196e71196e721a6e741a6e751b6e771c6d781c6d7a1d6d7c1d6d7d1e6d7f1e6c801f6c82206c84206b85216b87216b88226a8a226a8c23698d23698f24699025689225689326679526679727669827669a28659b29649d29649f2a63a02a63a22b62a32c61a52c60a62d60a82e5fa92e5eab2f5ead305dae305cb0315bb1325ab3325ab43359b63458b73557b93556ba3655bc3754bd3853bf3952c03a51c13a50c33b4fc43c4ec63d4dc73e4cc83f4bca404acb4149cc4248ce4347cf4446d04545d24644d34743d44842d54a41d74b3fd84c3ed94d3dda4e3cdb503bdd513ade5238df5337e05536e15635e25734e35933e45a31e55c30e65d2fe75e2ee8602de9612bea632aeb6429eb6628ec6726ed6925ee6a24ef6c23ef6e21f06f20f1711ff1731df2741cf3761bf37819f47918f57b17f57d15f67e14f68013f78212f78410f8850ff8870ef8890cf98b0bf98c0af98e09fa9008fa9207fa9407fb9606fb9706fb9906fb9b06fb9d07fc9f07fca108fca309fca50afca60cfca80dfcaa0ffcac11fcae12fcb014fcb216fcb418fbb61afbb81dfbba1ffbbc21fbbe23fac026fac228fac42afac62df9c72ff9c932f9cb35f8cd37f8cf3af7d13df7d340f6d543f6d746f5d949f5db4cf4dd4ff4df53f4e156f3e35af3e55df2e661f2e865f2ea69f1ec6df1ed71f1ef75f1f179f2f27df2f482f3f586f3f68af4f88ef5f992f6fa96f8fb9af9fc9dfafda1fcffa4';
export const INFERNO = new Uint8Array(768);
for (let k = 0; k < 768; k++) INFERNO[k] = parseInt(HEX.substr(k * 2, 2), 16);

// ------------------------------------------------------------------ depth model
let pipe = null, backend = '';
export async function loadDepth(onProgress) {
  if (pipe) return backend;
  const T = await import(TFJS);
  const files = {};
  const progress_callback = (p) => {
    if (p.status === 'progress' && p.total) {
      files[p.file] = [p.loaded, p.total];
      const v = Object.values(files), got = v.reduce((s, f) => s + f[0], 0), all = v.reduce((s, f) => s + f[1], 0);
      onProgress?.(got / all, 'downloading the depth model (' + Math.round(all / 1e6) + ' MB, once; then cached)');
    }
  };
  if (navigator.gpu) {
    try {
      pipe = await T.pipeline('depth-estimation', DEPTH_MODEL, { device: 'webgpu', dtype: 'fp16', progress_callback });
      backend = 'WebGPU (graphics card)';
    } catch (e) { console.warn('WebGPU unavailable, using the CPU', e); pipe = null; }
  }
  if (!pipe) {
    pipe = await T.pipeline('depth-estimation', DEPTH_MODEL, { device: 'wasm', dtype: 'q8', progress_callback });
    backend = 'CPU (WebAssembly)';
  }
  pipe._raw = T.RawImage;
  return backend;
}

// Relative depth of a canvas (W x H): Float32Array, near = 1, far = 0, stretched over the picture
// (1st to 99.5th percentile) as a depth camera view is.
export async function estimateDepth(canvas) {
  const out = await pipe(pipe._raw.fromCanvas(canvas));
  const t = out.predicted_depth, dims = t.dims, h = dims[dims.length - 2], w = dims[dims.length - 1];
  const W = canvas.width, H = canvas.height, src = t.data, d = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const fy = Math.min(h - 1, Math.max(0, (y + 0.5) * h / H - 0.5)), y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), ay = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = Math.min(w - 1, Math.max(0, (x + 0.5) * w / W - 0.5)), x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), ax = fx - x0;
      d[y * W + x] = (src[y0 * w + x0] * (1 - ax) + src[y0 * w + x1] * ax) * (1 - ay) + (src[y1 * w + x0] * (1 - ax) + src[y1 * w + x1] * ax) * ay;
    }
  }
  const s = []; for (let k = 0; k < d.length; k += 7) s.push(d[k]); s.sort((a, b) => a - b);
  const lo = s[Math.floor(s.length * 0.01)], hi = s[Math.min(s.length - 1, Math.floor(s.length * 0.995))], r = Math.max(hi - lo, 1e-6);
  for (let k = 0; k < d.length; k++) d[k] = Math.min(1, Math.max(0, (d[k] - lo) / r));
  return d;
}

// ------------------------------------------------------------------ the person's area
// Outline polygon (source px) -> mask at the working size.
export function maskFromOutline(c, scale, W, H) {
  const cv = new OffscreenCanvas(W, H), x = cv.getContext('2d', { willReadFrequently: true });
  x.fillStyle = '#fff'; x.beginPath();
  c.forEach(([px, py], k) => (k ? x.lineTo(px * scale, py * scale) : x.moveTo(px * scale, py * scale)));
  x.closePath(); x.fill();
  const a = x.getImageData(0, 0, W, H).data, m = new Uint8Array(W * H);
  for (let k = 0; k < m.length; k++) m[k] = a[k * 4] > 127 ? 1 : 0;
  return m;
}

function median(d, m) {
  const v = []; for (let k = 0; k < m.length; k++) if (m[k]) v.push(d[k]);
  if (!v.length) return 0.5; v.sort((a, b) => a - b); return v[v.length >> 1];
}

// Snap the outline to the depth map: within a narrow band around the edge, pixels that are as near
// as the body next to them join the person, edge pixels that drop away (background) leave it. The
// band is narrow, so goods at the same depth (a lap full of vegetables) are not swallowed.
export function refineMask(m0, d, W, H) {
  const band = Math.max(3, Math.round(0.012 * Math.max(W, H)));
  const dp = median(d, m0), m = m0.slice();
  for (let k = 0; k < m.length; k++) if (m[k] && d[k] < dp - 0.22) m[k] = 0; // far behind the person
  const N = [-1, 1, -W, W];
  for (let it = 0; it < band; it++) {        // peel edge pixels that are much farther than the body inside
    const drop = [];
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const k = y * W + x; if (!m[k]) continue;
      let s = 0, n = 0, edge = false;
      for (const o of N) { if (m[k + o]) { s += d[k + o]; n++; } else edge = true; }
      if (edge && n && d[k] < s / n - 0.045) drop.push(k);
    }
    if (!drop.length) break; for (const k of drop) m[k] = 0;
  }
  for (let it = 0; it < band; it++) {        // grow into pixels as near as the body next to them
    const add = [];
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const k = y * W + x; if (m[k]) continue;
      let best = -1; for (const o of N) if (m[k + o] && d[k + o] > best) best = d[k + o];
      if (best >= 0 && d[k] >= best - 0.012 && d[k] > dp - 0.12) add.push(k);
    }
    if (!add.length) break; for (const k of add) m[k] = 1;
  }
  return keepConnected(m, m0, W, H, band);
}

// Keep only the parts of m connected to the core of the original outline.
function keepConnected(m, m0, W, H, r) {
  const out = new Uint8Array(m.length), st = [];
  for (let y = r; y < H - r; y += 2) for (let x = r; x < W - r; x += 2) {
    const k = y * W + x;
    if (m[k] && m0[k] && m0[k - r] && m0[k + r] && m0[k - r * W] && m0[k + r * W]) { out[k] = 1; st.push(k); }
  }
  while (st.length) {
    const k = st.pop(), x = k % W;
    if (x > 0 && m[k - 1] && !out[k - 1]) { out[k - 1] = 1; st.push(k - 1); }
    if (x < W - 1 && m[k + 1] && !out[k + 1]) { out[k + 1] = 1; st.push(k + 1); }
    if (k >= W && m[k - W] && !out[k - W]) { out[k - W] = 1; st.push(k - W); }
    if (k < m.length - W && m[k + W] && !out[k + W]) { out[k + W] = 1; st.push(k + W); }
  }
  let any = 0; for (let k = 0; k < out.length; k++) any |= out[k];
  return any ? out : m;
}

// ------------------------------------------------------------------ change between drawn frames
// Not just area(i) - area(i-1): an arm swinging from left to right keeps the area and would show
// 0 %. Changed = pixels covered in only one of the two frames, plus pixels covered in both whose
// depth (relative to the person's own middle) moved towards or away from the camera.
// change % = changed / covered in either frame.
export function changeBetween(a, b, W, H) {
  if (!a || !b) return null;
  const ma = median(toF(a.depth), a.mask), mb = median(toF(b.depth), b.mask);
  // outlines wobble by a pixel or two between frames: changes that close to the other outline are not movement
  const r = Math.max(1, Math.round(W / 320)), da = dilate(a.mask, W, H, r), db = dilate(b.mask, W, H, r);
  let uni = 0, gained = 0, lost = 0, moved = 0;
  for (let k = 0; k < a.mask.length; k++) {
    const p = a.mask[k], q = b.mask[k];
    if (!p && !q) continue; uni++;
    if (q && !p) { if (!da[k]) gained++; } else if (p && !q) { if (!db[k]) lost++; }
    else if (Math.abs((b.depth[k] / 255 - mb) - (a.depth[k] / 255 - ma)) > 0.08) moved++;
  }
  const areaA = a.area, areaB = b.area;
  return { change: uni ? 100 * (gained + lost + moved) / uni : 0, gained: uni ? 100 * gained / uni : 0,
           lost: uni ? 100 * lost / uni : 0, depthMoved: uni ? 100 * moved / uni : 0,
           areaChange: areaA ? 100 * (areaB - areaA) / areaA : 0 };
}
function dilate(m, W, H, r) { // square dilation, separable
  const t = new Uint8Array(m.length), o = new Uint8Array(m.length);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let v = 0; for (let q = Math.max(0, x - r); q <= Math.min(W - 1, x + r) && !v; q++) v = m[y * W + q]; t[y * W + x] = v;
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let v = 0; for (let q = Math.max(0, y - r); q <= Math.min(H - 1, y + r) && !v; q++) v = t[q * W + x]; o[y * W + x] = v;
  }
  return o;
}
function toF(u8) { const f = new Float32Array(u8.length); for (let k = 0; k < u8.length; k++) f[k] = u8[k] / 255; return f; }
