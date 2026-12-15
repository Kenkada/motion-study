// Author: Pranjal Singh Sesodia
// depth.js - the Depth Study page. Open a video, find everyone in it, choose the person, then for
// every N frames: the depth map of the whole picture, the person's exact outline, and the
// clean-up, exactly as the desktop sketch tool does them. Everything runs on this computer.
import { makeZip } from '../zip.js';
import { CFG, loadCV, session, MODELS, hasGPU } from './lib/runtime.js';
import { Video } from './lib/video.js';
import * as PL from './lib/pipeline.js';
import { depthFull } from './lib/depth.js';
import { overlayLayers, overlayImage, overlayGif, toCanvas, pngBlob, fmt2 } from './lib/sheets.js';

const $ = (s) => document.querySelector(s);

// where the models are served from: ?models=<url> overrides; a local dev server serves /__models/
const LOCAL = ['localhost', '127.0.0.1'].includes(location.hostname);
CFG.models = new URLSearchParams(location.search).get('models') || (LOCAL ? '/__models/' : 'models/');
// on the site the bigger models are kept in pieces under 100 MB (GitHub's limit per file)
if (CFG.models !== '/__models/') CFG.parts = { 'yolox_m_humanart.onnx': 2, 'rtmw-x_384x288.onnx': 3, 'sam21bp_encoder.onnx': 4, 'depth_anything_v2_vits.onnx': 2 };
const st = { video: null, T: null, people: [], tid: null, res: null, out: null, view: 'depth', abort: null, opened: 0, frames: [], layers: new Map(), gifs: new Map(), tok: 0 };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function step(name) {
  for (const s of ['open', 'pick', 'run', 'done']) {
    $('#s-' + s).hidden = s !== name && !(name === 'done' && s === 'run');
    document.querySelector(`.steps [data-step=${s}]`).classList.toggle('on', s === name);
  }
  $('#s-time').hidden = !(name === 'run' || name === 'done');
}
// phones and tablets: the models are too heavy for them, so say so before anything is downloaded
const PHONE = !!navigator.userAgentData?.mobile || /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
if (PHONE) {
  const p = Object.assign(document.createElement('p'), { id: 'phone-note', className: 'note', role: 'note' });
  p.append(Object.assign(document.createElement('strong'), { textContent: 'Please open this page on a laptop. ' }),
    'It needs Chrome or Edge on a computer with a graphics card, and downloads about 770 MB on the first visit, so it is not expected to work on a phone or tablet. You can film on your phone and move the video to the laptop.');
  $('#drop').before(p);
} else if (!hasGPU()) { $('#gpu-note').hidden = false; $('#gpu-note').textContent = 'This browser has no WebGPU: the models will run on the processor, which is many times slower. Chrome or Edge on a computer with a graphics card is recommended.'; }

// ------------------------------------------------------------------ model downloads with progress
const MB = (b) => Math.round(b / 1e6);
async function models(names, show) {
  const total = names.reduce((s, n) => s + MODELS[n].mb, 0); let before = 0;
  for (const n of names) {
    await session(n, (got) => show((before * 1e6 + got) / (total * 1e6), `downloading the models: ${MB(before * 1e6 + got)} of ${total} MB (once; kept for next time)`));
    before += MODELS[n].mb;
  }
}

// ------------------------------------------------------------------ 1 open
const drop = $('#drop'), file = $('#file');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) open(e.dataTransfer.files[0]); });
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } });
file.addEventListener('change', () => { if (file.files[0]) open(file.files[0]); file.value = ''; });

async function open(f) {
  $('#open-err').textContent = '';
  try {
    st.video = await Video.open(f); st.T = null; st.res = null; st.out = null;
    step('pick'); everyHint(); findPeople();
  } catch (e) { console.error(e); $('#open-err').textContent = 'Could not open this video: ' + e.message; }
}

// ------------------------------------------------------------------ 2 find everyone, choose the person
const pp = $('#pp-canvas'), ppx = pp.getContext('2d');
function bar(sel, frac, text) { $(sel + '-bar').style.width = (100 * Math.min(1, frac)) + '%'; $(sel + '-pct').textContent = text ?? Math.round(100 * frac) + '%'; }
function bgrToCanvas(bgr, W, H, canvas, maxW = 960) {
  const s = Math.min(1, maxW / W), w = Math.round(W * s), h = Math.round(H * s);
  const big = new OffscreenCanvas(W, H), id = new ImageData(W, H), d = id.data;
  for (let p = 0; p < W * H; p++) { d[4 * p] = bgr[3 * p + 2]; d[4 * p + 1] = bgr[3 * p + 1]; d[4 * p + 2] = bgr[3 * p]; d[4 * p + 3] = 255; }
  big.getContext('2d').putImageData(id, 0, 0);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  canvas.getContext('2d').drawImage(big, 0, 0, w, h);
  return s;
}
async function findPeople() {
  const v = st.video, run = ++st.opened;
  $('#people').innerHTML = ''; $('#start').disabled = true; $('#pick-err').textContent = '';
  $('#pp-title').textContent = 'Finding everyone in the video…'; $('#pp-stop').disabled = false;
  $('#pp-sub').textContent = `${v.W}×${v.H}, ${v.N} frames, ${v.fps.toFixed(2)} fps` + (v.exact ? '' : ' · ' + (v.notes.join('; ') || 'not an MP4') + ': frames may differ slightly from the desktop version');
  st.abort = new AbortController();
  try {
    await models(['yolox'], (f, m) => bar('#pp', f, m));
    const t0 = performance.now();
    const { T, people } = await PL.peoplePass(v, {
      signal: st.abort.signal,
      onProgress: (p) => { const el = (performance.now() - t0) / 1000, left = el / Math.max(p, 1e-3) * (1 - p); bar('#pp', p, `${Math.round(100 * p)}%` + (p > 0.03 ? ` · about ${Math.ceil(left / 60)} min left` : '')); },
      onFrame: async (fi, img, info) => {
        if (fi % 6 && !info.cut) return;
        const s = bgrToCanvas(img.data, v.W, v.H, pp);
        if (info.found) for (const q of info.found) {
          const [x0, y0, x1, y1] = q.box.map((c) => c * s); ppx.lineWidth = 2; ppx.strokeStyle = '#ffd400'; ppx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        }
        await sleep(0);
      },
    });
    if (run !== st.opened) return;
    st.T = T; st.people = people;
    bar('#pp', 1, 'done'); $('#pp-stop').disabled = true;
    $('#pp-title').textContent = people.length ? `${people.length} ${people.length === 1 ? 'person' : 'people'} found` : 'No one was found in this video';
    await showPeople();
  } catch (e) {
    if (e.name === 'AbortError') { $('#pp-title').textContent = 'Stopped.'; return; }
    console.error(e); $('#pick-err').textContent = 'Something went wrong: ' + e.message;
  }
}
$('#pp-stop').addEventListener('click', () => { st.abort?.abort(); $('#pp-stop').disabled = true; });
async function showPeople() {
  const v = st.video, P = st.people.slice(0, 12), want = [...new Set(P.map((p) => p.frame))].sort((a, b) => a - b), thumbs = new Map();
  for await (const { f, bgr } of v.read(want)) {
    for (const p of P.filter((q) => q.frame === f)) {
      const [x0, y0, x1, y1] = p.box.map(Math.trunc), pad = Math.trunc(0.1 * (y1 - y0));
      const a = Math.max(0, x0 - pad), b = Math.max(0, y0 - pad), c = Math.min(v.W, x1 + pad), d = Math.min(v.H, y1 + pad);
      const cnv = document.createElement('canvas'), h = 150, w = Math.max(1, Math.round(150 * (c - a) / Math.max(1, d - b)));
      cnv.width = w; cnv.height = h;
      const full = new OffscreenCanvas(c - a, d - b), id = new ImageData(c - a, d - b), dd = id.data;
      for (let y = b; y < d; y++) for (let x = a; x < c; x++) { const s = (y * v.W + x) * 3, o = ((y - b) * (c - a) + x - a) * 4; dd[o] = bgr[s + 2]; dd[o + 1] = bgr[s + 1]; dd[o + 2] = bgr[s]; dd[o + 3] = 255; }
      full.getContext('2d').putImageData(id, 0, 0); cnv.getContext('2d').drawImage(full, 0, 0, w, h);
      thumbs.set(p.id, cnv);
    }
  }
  $('#people').innerHTML = '';
  P.forEach((p) => {
    const b = document.createElement('button'); b.className = 'person'; b.dataset.id = p.id;
    b.append(thumbs.get(p.id) || document.createElement('span'));
    const cap = document.createElement('span'); cap.textContent = `#${p.id} · seen ${(p.seen / v.fps).toFixed(0)} s`; b.append(cap);
    b.onclick = () => choose(p); $('#people').append(b);
  });
  if (P[0]) await choose(P[0]);
}
function markPerson(p) {
  const s = pp.width / st.video.W, [x0, y0, x1, y1] = p.box.map((c) => c * s);
  ppx.lineWidth = 4; ppx.strokeStyle = '#ffd400'; ppx.strokeRect(x0, y0, x1 - x0, y1 - y0);
}
async function choose(p) {
  st.tid = p.id; $('#start').disabled = false;
  [...$('#people').children].forEach((b) => b.classList.toggle('sel', +b.dataset.id === p.id));
  for await (const { bgr } of st.video.read([p.frame])) { bgrToCanvas(bgr, st.video.W, st.video.H, pp); markPerson(p); }
  everyHint();
}
function everyHint() {
  const v = st.video; if (!v) return;
  const e = Math.max(1, +$('#every').value || 20), n = Math.floor((v.N - 1) / e) + 1;
  $('#every-s').textContent = '= every ' + (e / v.fps).toFixed(2) + ' s';
  $('#estimate').textContent = `Up to ${n} drawings (fewer where the person is not in the picture); roughly ${Math.max(1, Math.round(n * 9 / 60))} min.`;
}
$('#every').addEventListener('input', everyHint);

// ------------------------------------------------------------------ 3 working
const live = $('#live-canvas'), lx = live.getContext('2d');
const phase = (t) => { $('#phase').textContent = t; };
function animate(ms, fn) {
  return new Promise((res) => { const t0 = performance.now(); const tick = () => { const a = Math.min(1, (performance.now() - t0) / ms); fn(a); if (a < 1) requestAnimationFrame(tick); else res(); }; tick(); });
}
function depthCanvas(cv, depth) { return toCanvas({ img: depthFull(cv, depth), w: depth.w, h: depth.h, ch: 3 }); }
function personCanvas(cv, depth, m) { // the person's depth on black
  const col = depthFull(cv, depth); for (let p = 0; p < m.length; p++) if (!m[p]) col[3 * p] = col[3 * p + 1] = col[3 * p + 2] = 0;
  return toCanvas({ img: col, w: depth.w, h: depth.h, ch: 3 });
}
function addToStrip(rec, pc) {
  const fig = document.createElement('figure'), c = document.createElement('canvas');
  const s = pc.width / st.res_meta.W, h = rec.holes, side = Math.max(h.w, h.h) * s * 1.1 + 6, cx = (h.x0 + h.w / 2) * s, cy = (h.y0 + h.h / 2) * s;
  c.width = 160; c.height = 160; const x = c.getContext('2d'); x.fillStyle = '#000'; x.fillRect(0, 0, 160, 160);
  if (h.w) x.drawImage(pc, cx - side / 2, cy - side / 2, side, side, 0, 0, 160, 160);
  const cap = document.createElement('figcaption'); cap.textContent = fmt2(rec.t) + ' s' + (rec.change ? ' · ' + rec.change.change.toFixed(0) + ' %' : '');
  fig.append(c, cap); $('#strip').prepend(fig);
}

$('#start').addEventListener('click', run);
async function run() {
  if (st.tid === null) return;
  const v = st.video, every = Math.max(1, Math.round(+$('#every').value || 20)), anim = $('#animate').checked;
  st.res = null; st.out = null; st.frames = []; st.layers = new Map(); st.gifs = new Map(); st.abort = new AbortController(); st.res_meta = { W: v.W, H: v.H };
  $('#strip').innerHTML = ''; $('#tl-body').innerHTML = ''; step('run'); $('#stop').disabled = false;
  $('#run-title').textContent = 'Working…'; $('#run-sub').textContent = hasGPU() ? 'on this computer\'s graphics card' : 'on the processor (no WebGPU): slow';
  live.width = 960; live.height = Math.round(v.H * 960 / v.W); lx.fillStyle = '#000'; lx.fillRect(0, 0, live.width, live.height);
  const t0 = performance.now(); let frameBmp = null;
  try {
    phase('loading the models…');
    await models(PL.STAGE_MODELS.study, (f, m) => bar('#run', f, m));
    const cv = await loadCV();
    phase('body and hand joints around every drawing…');
    st.res = await PL.study(v, st.T, st.tid, {
      every, signal: st.abort.signal,
      onStage: (s, p, m) => {
        const el = (performance.now() - t0) / 1000, tot = s === 'pose' ? 0.25 * p : 0.25 + 0.75 * p;
        const left = el / Math.max(tot, 1e-3) * (1 - tot);
        bar('#run', tot, `${m}` + (tot > 0.05 ? ` · about ${Math.ceil(left / 60)} min left` : ''));
      },
      onFrame: async (ev) => {
        if (ev.kind === 'frame') {
          bgrToCanvas(ev.bgr, v.W, v.H, live); frameBmp = await createImageBitmap(live);
          phase('1 · depth of the whole picture · ' + fmt2(ev.f / v.fps) + ' s');
        } else if (ev.kind === 'depth') {
          const dc = depthCanvas(cv, ev.depth);
          if (anim) await animate(450, (a) => { lx.drawImage(frameBmp, 0, 0); const h = Math.round(a * live.height); if (h) lx.drawImage(dc, 0, 0, dc.width, Math.max(1, Math.round(a * dc.height)), 0, 0, live.width, h); });
          else lx.drawImage(dc, 0, 0, live.width, live.height);
          st.lastDepth = dc; phase('2 · finding the person\'s exact outline · ' + fmt2(ev.f / v.fps) + ' s');
        } else if (ev.kind === 'person') {
          const pc = personCanvas(cv, ev.depth, ev.rec.mask960);
          phase('2 · the person extracted from the depth map · ' + fmt2(ev.f / v.fps) + ' s');
          if (anim) { await animate(500, (a) => { lx.globalAlpha = 1; lx.drawImage(st.lastDepth, 0, 0, live.width, live.height); lx.globalAlpha = a; lx.drawImage(pc, 0, 0, live.width, live.height); lx.globalAlpha = 1; }); await sleep(150); }
          else lx.drawImage(pc, 0, 0, live.width, live.height);
          st.frames.push(ev.rec); addToStrip(ev.rec, pc); timeline();
        }
      },
    });
    phase('drawing the grids…'); bar('#run', 1, 'drawing the grids…'); await sleep(30);
    st.out = await PL.render(st.res); st.out.selection.every = every;
    finish();
  } catch (e) {
    phase('');
    if (e.name === 'AbortError') $('#run-title').textContent = st.frames.length ? `Stopped after ${st.frames.length} drawings (the timeline below keeps them).` : 'Stopped before the first drawing.';
    else { console.error(e); $('#run-title').textContent = 'Stopped by an error: ' + e.message; }
  }
  $('#stop').disabled = true;
}
$('#stop').addEventListener('click', () => { st.abort?.abort(); $('#stop').disabled = true; $('#run-title').textContent = 'Stopping…'; });

// ------------------------------------------------------------------ timeline
const tl = $('#tl'), tip = $('#tl-tip');
let bars = [];
const INF = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
const inferno = (t) => { const x = Math.min(1, Math.max(0, t)) * 7, k = Math.min(6, Math.floor(x)), a = x - k; return INF[k].map((c, q) => Math.round(c + (INF[k + 1][q] - c) * a)); };
function timeline() {
  const fr = st.frames;
  $('#tl-body').innerHTML = fr.map((f, k) => `<tr><td>${k + 1}</td><td>${f.f}</td><td>${fmt2(f.t)}</td><td>${f.dur.toFixed(2)}</td><td>${f.areaPct.toFixed(2)}</td>` +
    (f.change ? `<td><strong>${f.change.change.toFixed(1)}</strong></td><td>${f.change.gained.toFixed(1)}</td><td>${f.change.lost.toFixed(1)}</td><td>${f.change.depthMoved.toFixed(1)}</td><td>${f.change.areaChange >= 0 ? '+' : ''}${f.change.areaChange.toFixed(1)}</td>`
      : '<td>–</td><td>–</td><td>–</td><td>–</td><td>–</td>') + '</tr>').join('');
  const r = tl.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  tl.width = Math.max(1, r.width * dpr); tl.height = Math.max(1, r.height * dpr);
  const x = tl.getContext('2d'); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, r.width, r.height);
  const css = getComputedStyle(document.documentElement);
  bars = drawChart(x, r.width, r.height, fr, { ink: css.getPropertyValue('--ink').trim() || '#222', muted: css.getPropertyValue('--muted').trim() || '#777', line: css.getPropertyValue('--line').trim() || '#ddd', font: 11, L: 44, R: 10, T: 10, B: 26 });
}
// the bar chart: x = time in the video, each bar as wide as its drawing lasts, height = change %
function drawChart(x, W, H, fr, { ink, muted, line, font, L, R, T, B }) {
  const v = st.video, w = W - L - R, h = H - T - B;
  const t1 = v.N / v.fps, sx = (t) => L + t / Math.max(t1, 1e-6) * w;
  const top = Math.max(10, Math.ceil(Math.max(0, ...fr.map((f) => f.change?.change || 0)) / 10) * 10), sy = (val) => T + h - val / top * h;
  x.font = `${font}px system-ui, sans-serif`; x.fillStyle = muted; x.strokeStyle = line; x.lineWidth = 1; x.textBaseline = 'middle';
  x.textAlign = 'right';
  for (let val = 0; val <= top; val += top / 4) { x.beginPath(); x.moveTo(L, Math.round(sy(val)) + 0.5); x.lineTo(L + w, Math.round(sy(val)) + 0.5); x.stroke(); x.fillText(Math.round(val) + ' %', L - 6, sy(val)); }
  x.textAlign = 'center'; x.textBaseline = 'top';
  const stepS = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300].find((q) => t1 / q <= 12) || 600;
  for (let t = 0; t <= t1 + 1e-9; t += stepS) x.fillText(t.toFixed(stepS < 1 ? 1 : 0) + ' s', sx(t), T + h + 6);
  const out = [];
  for (const f of fr) {
    const bx = sx(f.t), bw = Math.max(1, sx(f.t + f.dur) - bx - 1), val = f.change ? f.change.change : 0, by = sy(val);
    const [cr, cg, cb] = inferno(0.15 + 0.8 * Math.min(1, val / Math.max(top, 1)));
    x.fillStyle = `rgb(${cr},${cg},${cb})`; x.fillRect(bx, by, bw, T + h - by || 1);
    out.push({ x0: bx, x1: bx + bw, f });
  }
  x.strokeStyle = ink; x.beginPath(); x.moveTo(L, T + h + 0.5); x.lineTo(L + w, T + h + 0.5); x.stroke();
  x.textAlign = 'start'; x.textBaseline = 'alphabetic';
  return out;
}
// the same chart as a picture to keep: 1600 x 640 (drawn at 2x), white, with titles
function graphBlob() {
  const W = 1600, H = 640, sc = 2, c = document.createElement('canvas'); c.width = W * sc; c.height = H * sc;
  const x = c.getContext('2d'); x.setTransform(sc, 0, 0, sc, 0, 0); x.fillStyle = '#fff'; x.fillRect(0, 0, W, H);
  x.fillStyle = '#222'; x.font = '600 22px system-ui, sans-serif'; x.fillText(`How much the figure changes · ${st.video.name}`, 90, 38);
  x.fillStyle = '#666'; x.font = '14px system-ui, sans-serif';
  x.fillText(`Each bar is one drawn frame (every ${st.out?.selection.every ?? ''} frames): its width is how long it stands for, its height how much of the figure changed since the previous drawn frame.`, 90, 62);
  drawChart(x, W, H, st.frames, { ink: '#222', muted: '#555', line: '#e2e2e2', font: 15, L: 90, R: 30, T: 90, B: 70 });
  x.fillStyle = '#333'; x.font = '15px system-ui, sans-serif'; x.textAlign = 'center'; x.fillText('Time in the video', 90 + (W - 120) / 2, H - 16);
  x.save(); x.translate(24, 90 + (H - 160) / 2); x.rotate(-Math.PI / 2); x.fillText('Change since the previous drawing', 0, 0); x.restore();
  return new Promise((r) => c.toBlob(r, 'image/png'));
}
tl.addEventListener('mousemove', (e) => {
  const r = tl.getBoundingClientRect(), mx = e.clientX - r.left, b = bars.find((q) => mx >= q.x0 - 1 && mx <= q.x1 + 1);
  if (!b) { tip.hidden = true; return; }
  const f = b.f, c = f.change;
  tip.innerHTML = `<strong>${fmt2(f.t)} s</strong> · frame ${f.f} · lasts ${f.dur.toFixed(2)} s<br>` +
    (c ? `change ${c.change.toFixed(1)} % (gained ${c.gained.toFixed(1)}, lost ${c.lost.toFixed(1)}, depth moved ${c.depthMoved.toFixed(1)})<br>area ${c.areaChange >= 0 ? '+' : ''}${c.areaChange.toFixed(1)} %` : 'first drawing of this shot');
  tip.hidden = false; tip.style.left = Math.min(mx + 12, r.width - 260) + 'px'; tip.style.top = '8px';
});
tl.addEventListener('mouseleave', () => { tip.hidden = true; });
addEventListener('resize', () => { if (st.frames.length) timeline(); });

// ------------------------------------------------------------------ 4 results
const OPAC = [5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 100];
$('#opacity').innerHTML = OPAC.map((o) => `<option value="${o}"${o === 15 ? ' selected' : ''}>${o} %</option>`).join('');
const GIF = { 'gif-depth': 'depth', 'gif-line': 'line', 'gif-silhouette': 'silhouette' };
const note = (t) => { $('#out-note').textContent = t; };
function layersFor(s) { // every drawing of shot s at 1080 px in the shot's window, made once
  if (!st.layers.has(s)) st.layers.set(s, (async () => {
    const cv = await loadCV(), sh = st.out.shots[s]; note('preparing the overlaps…'); await sleep(30);
    return overlayLayers(cv, sh.frames.map((f) => st.res.recs.get(f)), st.res.meta, sh.window);
  })());
  return st.layers.get(s);
}
async function overlayImages(op, kind = 'line') {
  const parts = [];
  for (const s of Object.keys(st.out.shots)) parts.push({ s, im: overlayImage(await layersFor(s), kind, op / 100) });
  return parts;
}
function gifFor(kind, op, s, busy) {
  const key = `${kind}|${op}|${s}`;
  if (!st.gifs.has(key)) st.gifs.set(key, (async () => overlayGif(await loadCV(), await layersFor(s), kind, op / 100, { onStep: busy }))());
  return st.gifs.get(key);
}
const firstShot = () => Object.keys(st.out.shots)[0];
async function current() {
  if (st.view === 'overlay') return (await overlayImages(+$('#opacity').value))[0]?.im;
  return st.out.grids[st.view];
}
async function showOut() {
  const view = st.view, kind = GIF[view], tok = ++st.tok;
  document.querySelectorAll('.out-pick button').forEach((b) => b.classList.toggle('sel', b.dataset.k === view));
  $('#opacity-wrap').hidden = !(view === 'overlay' || kind);
  $('#dl-this').textContent = `Download this (${kind ? 'GIF' : 'PNG'})`;
  $('#out-canvas').hidden = !!kind; $('#out-gif').hidden = !kind; note('');
  try {
    if (kind) {
      const blob = await gifFor(kind, +$('#opacity').value, firstShot(), (a, n) => { if (tok === st.tok) note(`making the GIF: ${a} of ${n} drawings…`); });
      if (tok !== st.tok) return;
      if ($('#out-gif').src) URL.revokeObjectURL($('#out-gif').src);
      $('#out-gif').src = URL.createObjectURL(blob); note(`${(blob.size / 1e6).toFixed(1)} MB · plays in a loop, one drawing every 0.25 s`);
    } else {
      const im = await current(); if (tok !== st.tok) return;
      if (im) toCanvas(im, $('#out-canvas')); note('');
    }
  } catch (e) { console.error(e); note('Could not make this: ' + e.message); }
}
document.querySelectorAll('.out-pick button').forEach((b) => b.addEventListener('click', () => { st.view = b.dataset.k; showOut(); }));
$('#opacity').addEventListener('change', showOut);
function finish() {
  $('#run-title').textContent = `Done: ${st.out.tiles.length} drawings`; bar('#run', 1, 'done'); phase('');
  step('done'); showOut(); timeline(); $('#s-done').scrollIntoView({ behavior: 'smooth' });
}
const NAMES = { depth: 'grid_depth', silhouette: 'grid_silhouette', pair: 'grid_pair', line: 'grid_line', cloud: 'grid_cloud' };
const GIF_NAME = { depth: 'overlap_depth', line: 'overlap_line', silhouette: 'overlap_black_area' };
const base = () => (st.video?.name || 'video').replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_');
function save(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); }
const bytes = async (im) => new Uint8Array(await (await pngBlob(im)).arrayBuffer());
$('#dl-this').addEventListener('click', async () => {
  const op = $('#opacity').value, kind = GIF[st.view];
  if (kind) { save(await gifFor(kind, +op, firstShot(), () => {}), `${base()}_${GIF_NAME[kind]}_${op}pct.gif`); return; }
  const name = st.view === 'overlay' ? `overlay_line_${op}pct.png` : NAMES[st.view] + '.png';
  save(await pngBlob(await current()), base() + '_' + name);
});
function csv() {
  const rows = [['drawing', 'frame', 'time_s', 'duration_s', 'area_pct_of_picture', 'change_pct', 'gained_pct', 'lost_pct', 'depth_moved_pct', 'area_change_pct']];
  st.frames.forEach((f, k) => rows.push([k + 1, f.f, f.t.toFixed(3), f.dur.toFixed(3), f.areaPct.toFixed(3),
    ...(f.change ? ['change', 'gained', 'lost', 'depthMoved', 'areaChange'].map((q) => f.change[q].toFixed(2)) : ['', '', '', '', ''])]));
  return rows.map((r) => r.join(',')).join('\n') + '\n';
}
$('#dl-csv').addEventListener('click', () => save(new Blob([csv()], { type: 'text/csv' }), base() + '_timeline.csv'));
$('#dl-graph').addEventListener('click', async () => save(await graphBlob(), base() + '_timeline.png'));
async function frameFiles(files, busy) { // frames/fNNNNN_<kind>.png at 640 px, as the desktop version
  const fr = st.out.tiles.map((t) => t.f);
  for (let k = 0; k < fr.length; k++) {
    const T = await PL.frameTiles(st.res, fr[k]), n = 'frames/f' + String(fr[k]).padStart(5, '0') + '_';
    if (T) for (const kind of ['silhouette', 'line', 'cloud', 'depth', 'pair']) if (T[kind]) {
      files.push({ name: n + kind + '.png', data: await bytes({ img: T[kind], w: kind === 'pair' ? 2 * T.size : T.size, h: T.size, ch: kind === 'depth' || kind === 'pair' ? 3 : 1 }) });
    }
    busy(k + 1, fr.length);
  }
}
async function zipButton(btn, fill, name) {
  const label = btn.textContent; btn.disabled = true;
  try { const files = []; await fill(files, (a, b) => { btn.textContent = `Preparing ${a}/${b}…`; }); save(await makeZip(files), name); }
  catch (e) { console.error(e); alert('Could not make the ZIP: ' + e.message); }
  finally { btn.disabled = false; btn.textContent = label; }
}
$('#dl-frames').addEventListener('click', (e) => zipButton(e.currentTarget, frameFiles, base() + '_frames.zip'));
$('#dl-all').addEventListener('click', (e) => zipButton(e.currentTarget, async (files, busy) => {
  for (const [k, im] of Object.entries(st.out.grids)) files.push({ name: NAMES[k] + '.png', data: await bytes(im) });
  const multi = Object.keys(st.out.shots).length > 1;
  for (const o of [10, 15, 20, 30]) for (const { s, im } of await overlayImages(o)) files.push({ name: `overlay_line_${o}pct` + (multi ? `_shot${s}` : '') + '.png', data: await bytes(im) });
  const op = +$('#opacity').value;
  for (const kind of ['depth', 'line', 'silhouette']) for (const s of Object.keys(st.out.shots)) {
    const g = await gifFor(kind, op, s, (a, n) => { busy(`${kind} GIF ${a}`, n); });
    files.push({ name: `${GIF_NAME[kind]}_${op}pct` + (multi ? `_shot${s}` : '') + '.gif', data: new Uint8Array(await g.arrayBuffer()) });
  }
  files.push({ name: 'timeline.csv', data: csv() });
  files.push({ name: 'timeline.png', data: new Uint8Array(await (await graphBlob()).arrayBuffer()) });
  files.push({ name: 'selection.json', data: JSON.stringify({ ...st.out.selection, subject: st.tid }, null, 1) });
  await frameFiles(files, busy);
}, base() + '_depth_study.zip'));
$('#again').addEventListener('click', () => { step('pick'); });
