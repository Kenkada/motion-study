// Author: Pranjal Singh Sesodia
// runtime.js - loads OpenCV.js (the browser build of the OpenCV used by the Python engine) and
// ONNX Runtime Web, and opens the models: on the graphics card (WebGPU) where it computes them
// correctly, on the CPU (WebAssembly) otherwise.

export const CFG = {
  ort: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/',
  opencv: 'https://cdn.jsdelivr.net/npm/@techstark/opencv-js@5.0.0-release.1/dist/opencv.js',
  models: '',          // set by the page: where the .onnx files are served from
};
export const MODELS = {
  yolox: { file: 'yolox_m_humanart.onnx', mb: 101, ep: 'webgpu' },
  rtmw: { file: 'rtmw-x_384x288.onnx', mb: 229, ep: 'webgpu' },
  samEnc: { file: 'sam21bp_encoder.onnx', mb: 306, ep: 'webgpu' },
  // the decoder gives wrong masks on WebGPU (checked): it runs on the CPU, where it is exact
  samDecMulti: { file: 'sam21bp_decoder_multi.onnx', mb: 17, ep: 'wasm' },
  samDecSingle: { file: 'sam21bp_decoder_single.onnx', mb: 17, ep: 'wasm' },
  depth: { file: 'depth_anything_v2_vits.onnx', mb: 99, ep: 'webgpu' },
};

let cvP = null;
export function loadCV() {
  if (!cvP) cvP = new Promise((res, rej) => {
    const s = document.createElement('script'); s.src = CFG.opencv; s.async = true;
    s.onload = async () => {
      let c = window.cv;
      if (c && typeof c.then === 'function') c = await c;
      if (!c.Mat) await new Promise((r) => { c.onRuntimeInitialized = r; });
      window.cv = c; res(c);
    };
    s.onerror = () => rej(new Error('could not load OpenCV.js'));
    document.head.appendChild(s);
  });
  return cvP;
}

let ortP = null;
export function loadORT() {
  if (!ortP) ortP = import(CFG.ort + 'ort.all.min.mjs').then((ort) => {
    ort.env.wasm.wasmPaths = CFG.ort;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
    return ort;
  });
  return ortP;
}

// Model bytes, from the browser's cache after the first visit. The cache keeps each model in
// 64 MB entries (browsers refuse very large single entries) plus a count, written last.
// CFG.parts: where files are kept in pieces under 100 MB (file.part00, file.part01, ...), how many.
const CACHE = 'depth-study-models-v2', PIECE = 64 * 1024 * 1024;
async function fromCache(cache, url) {
  const n = await cache.match(url + '?n'); if (!n) return null;
  const count = +(await n.text()), parts = [];
  for (let k = 0; k < count; k++) { const r = await cache.match(url + '?piece=' + k); if (!r) return null; parts.push(new Uint8Array(await r.arrayBuffer())); }
  const buf = new Uint8Array(parts.reduce((s, p) => s + p.length, 0)); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  return buf;
}
async function toCache(cache, url, buf) {
  try {
    const count = Math.ceil(buf.length / PIECE);
    for (let k = 0; k < count; k++) await cache.put(url + '?piece=' + k, new Response(buf.subarray(k * PIECE, (k + 1) * PIECE)));
    await cache.put(url + '?n', new Response(String(count)));
  } catch { /* storage full: keep going without caching */ }
}
async function modelBytes(name, onProgress) {
  const url = CFG.models + MODELS[name].file, pieces = CFG.parts?.[MODELS[name].file] || 0;
  let cache = null;
  try {
    cache = await caches.open(CACHE); navigator.storage?.persist?.().catch(() => {});
    const hit = await fromCache(cache, url); if (hit) { onProgress?.(1, 1); return hit; }
  } catch { cache = null; }
  caches.delete('depth-study-models-v1').catch(() => {}); // an older layout
  const urls = pieces ? [...Array(pieces).keys()].map((k) => url + '.part' + String(k).padStart(2, '0')) : [url];
  const total = MODELS[name].mb * 1e6, parts = [];
  let got = 0;
  for (const u of urls) {
    const r = await fetch(u);
    if (!r.ok) throw new Error('could not download ' + MODELS[name].file + ' (' + r.status + ')');
    const rd = r.body.getReader();
    for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; onProgress?.(got, total); }
  }
  const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  if (cache) await toCache(cache, url, buf);
  return buf;
}

const sessions = {};
export async function session(name, onProgress) {
  if (sessions[name]) return sessions[name];
  const ort = await loadORT(), bytes = await modelBytes(name, onProgress);
  let ep = MODELS[name].ep;
  if (ep === 'webgpu' && !navigator.gpu) ep = 'wasm';
  try { sessions[name] = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' }); }
  catch (e) { if (ep === 'wasm') throw e; sessions[name] = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] }); }
  sessions[name]._ep = ep;
  return sessions[name];
}
export async function run(name, feeds) {
  const ort = await loadORT(), s = await session(name), f = {};
  for (const [k, v] of Object.entries(feeds)) f[k] = v instanceof ort.Tensor ? v : new ort.Tensor(v.type || 'float32', v.data, v.dims);
  return s.run(f);
}
export const hasGPU = () => !!navigator.gpu;
