// Author: Pranjal Singh Sesodia
// depth.js - the Depth Study page: open a video, choose a person, follow them, and every N frames
// make the depth map of the whole picture, cut the person out of it, and measure how much the
// figure changed. Everything runs in this browser.
import * as engine from '../engine.js';
import { makeZip } from '../zip.js';
import * as core from './depthcore.js';
import * as draw from './depthdraw.js';

const $ = (s) => document.querySelector(s);
const st = { src: null, meta: null, people: [], chosen: null, frames: [], W: 0, H: 0, scale: 1,
             start: 0, end: 0, every: 20, stop: false, running: false, out: 'depth', win: null };
let queue = Promise.resolve();
const withSrc = (fn) => { const p = queue.then(fn, fn); queue = p.catch(() => {}); return p; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const frameTime = (f) => f.t.toFixed(2) + ' s';

// ------------------------------------------------------------------ steps
function step(name) {
  for (const s of ['open', 'pick', 'run', 'done']) {
    $('#s-' + s).hidden = s !== name;
    document.querySelector(`.steps [data-step=${s}]`).classList.toggle('on', s === name);
  }
  $('#s-time').hidden = !(name === 'run' || name === 'done');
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
    st.src = new engine.BrowserVideo(f);
    st.meta = await st.src.open();
    st.W = Math.min(640, st.meta.width); st.H = Math.round(st.meta.height * st.W / st.meta.width); st.scale = st.W / st.meta.width;
    $('#pick-frame').max = st.meta.count - 1; $('#pick-frame').value = 0;
    step('pick'); everyHint(); loadPick(0);
  } catch (e) { $('#open-err').textContent = 'Could not open this video: ' + e.message; }
}

// ------------------------------------------------------------------ 2 choose the person
const pc = $('#pick-canvas');
let pickImg = null, pickSeq = 0;
async function loadPick(i) {
  const seq = ++pickSeq;
  st.chosen = null; $('#start').disabled = true; $('#people').innerHTML = '';
  $('#pick-t').textContent = (i / st.meta.fps).toFixed(2) + ' s · frame ' + i;
  $('#pick-msg').textContent = 'loading the person models…';
  try {
    const people = await withSrc(async () => {
      const img = await st.src.frame(i);
      const s = Math.min(1, 1100 / st.meta.width);
      pc.width = Math.round(st.meta.width * s); pc.height = Math.round(st.meta.height * s);
      pc.getContext('2d').drawImage(img, 0, 0, pc.width, pc.height);
      pickImg = await createImageBitmap(pc);
      $('#pick-msg').textContent = 'finding people…';
      return engine.detectPeople(st.src, i, { quality: 'full', maxW: 960 });
    });
    if (seq !== pickSeq) return;
    st.people = people; st.start = i;
    $('#pick-msg').textContent = people.length ? 'click the person to follow' : 'no one found on this frame: try another frame';
    $('#people').innerHTML = '';
    people.forEach((p) => {
      const b = document.createElement('button'); b.textContent = 'Person ' + p.index; b.onclick = () => choose(p); $('#people').appendChild(b);
    });
    drawPick();
  } catch (e) { $('#pick-msg').textContent = ''; $('#pick-err').textContent = e.message; }
}
function drawPick() {
  if (!pickImg) return;
  const x = pc.getContext('2d'), s = pc.width / st.meta.width;
  x.drawImage(pickImg, 0, 0);
  for (const p of st.people) {
    const on = st.chosen === p, [x0, y0, x1, y1] = p.box.map((v) => v * s);
    x.lineWidth = on ? 4 : 2; x.strokeStyle = on ? '#ffd400' : '#ffffffcc'; x.strokeRect(x0, y0, x1 - x0, y1 - y0);
    x.fillStyle = on ? '#ffd400' : '#000000aa'; x.fillRect(x0, y0 - 22, 28, 22);
    x.fillStyle = on ? '#000' : '#fff'; x.font = 'bold 15px system-ui'; x.fillText(String(p.index), x0 + 8, y0 - 6);
  }
}
function choose(p) {
  st.chosen = p; drawPick(); $('#start').disabled = false;
  [...$('#people').children].forEach((b, k) => b.classList.toggle('sel', st.people[k] === p));
}
pc.addEventListener('click', (e) => {
  const r = pc.getBoundingClientRect(), s = st.meta.width / r.width, x = (e.clientX - r.left) * s, y = (e.clientY - r.top) * s;
  const hit = st.people.filter((p) => x >= p.box[0] && x <= p.box[2] && y >= p.box[1] && y <= p.box[3])
    .sort((a, b) => (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]) - (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]));
  if (hit[0]) choose(hit[0]);
});
let slideT = 0;
$('#pick-frame').addEventListener('input', () => {
  const i = +$('#pick-frame').value; $('#pick-t').textContent = (i / st.meta.fps).toFixed(2) + ' s · frame ' + i;
  clearTimeout(slideT); slideT = setTimeout(() => loadPick(i), 250);
});
function everyHint() {
  const e = Math.max(1, +$('#every').value || 20), n = Math.floor((st.meta.count - 1 - st.start) / e) + 1;
  $('#every-s').textContent = '= every ' + (e / st.meta.fps).toFixed(2) + ' s';
  $('#estimate').textContent = n + ' drawings from ' + (st.start / st.meta.fps).toFixed(1) + ' s to the end (' + st.meta.duration.toFixed(1) + ' s).';
}
$('#every').addEventListener('input', everyHint);
$('#pick-frame').addEventListener('change', everyHint);

// ------------------------------------------------------------------ 3 working
const live = $('#live-canvas'), lx = live.getContext('2d');
const work = Object.assign(document.createElement('canvas'), {}), wx = () => work.getContext('2d', { willReadFrequently: true });

function progress(frac, text) {
  $('#run-bar').style.width = (100 * Math.min(1, frac)) + '%'; $('#run-pct').textContent = text || Math.round(100 * frac) + '%';
}
const phase = (t) => { $('#phase').textContent = t; };

// waiting for the depth model: a scan line sweeps over the picture
function scanWhile(promise, frameBmp) {
  let on = true, t0 = performance.now();
  const tick = () => {
    if (!on) return;
    const y = ((performance.now() - t0) / 900 % 1) * live.height;
    lx.drawImage(frameBmp, 0, 0, live.width, live.height);
    const g = lx.createLinearGradient(0, y - 40, 0, y + 4); g.addColorStop(0, 'rgba(255,190,60,0)'); g.addColorStop(1, 'rgba(255,190,60,.55)');
    lx.fillStyle = g; lx.fillRect(0, y - 40, live.width, 44);
    requestAnimationFrame(tick);
  };
  tick();
  return promise.finally(() => { on = false; });
}
function animate(ms, fn) {
  return new Promise((res) => {
    const t0 = performance.now();
    const tick = () => { const a = Math.min(1, (performance.now() - t0) / ms); fn(a); if (a < 1) requestAnimationFrame(tick); else res(); };
    tick();
  });
}
function outsideLayer(m, W, H) { // black where the person is not
  const im = new ImageData(W, H), a = im.data;
  for (let k = 0; k < m.length; k++) if (!m[k]) a[k * 4 + 3] = 255;
  const c = new OffscreenCanvas(W, H); c.getContext('2d').putImageData(im, 0, 0); return c;
}
function addToStrip(f) {
  const fig = document.createElement('figure'), c = document.createElement('canvas');
  const t = draw.tile(f, 'depth', draw.sharedWindow([f]), 184);
  c.width = t.width; c.height = t.height; c.getContext('2d').drawImage(t, 0, 0);
  const cap = document.createElement('figcaption'); cap.textContent = frameTime(f) + (f.change ? ' · ' + f.change.change.toFixed(0) + ' %' : '');
  fig.append(c, cap); $('#strip').prepend(fig);
}

function trackStep(every) { // follow the person on a few frames in between, so tracking holds
  for (let s = Math.max(1, Math.floor(every / 4)); s > 1; s--) if (every % s === 0) return s;
  return 1;
}

$('#start').addEventListener('click', run);
async function run() {
  if (!st.chosen) return;
  st.every = Math.max(1, Math.round(+$('#every').value || 20)); st.end = st.meta.count - 1;
  st.frames = []; st.stop = false; st.running = true; st.win = null;
  $('#strip').innerHTML = ''; $('#tl-body').innerHTML = '';
  step('run'); $('#run-title').textContent = 'Working…'; $('#stop').disabled = false;
  live.width = st.W; live.height = st.H; work.width = st.W; work.height = st.H;
  lx.fillStyle = '#000'; lx.fillRect(0, 0, live.width, live.height);
  const anim = $('#animate').checked, span = Math.max(1, st.end - st.start), t0 = performance.now();
  try {
    phase('loading the depth model…');
    const backend = await core.loadDepth((f, msg) => progress(f, msg));
    $('#run-sub').textContent = 'Depth on ' + backend;
    let last = null, drawn = 0;
    await withSrc(() => engine.analyse(st.src, {
      start: st.start, end: st.end, step: trackStep(st.every), box: st.chosen.box, quality: 'full', maxW: 960, hands: false,
      cancelled: () => st.stop,
      onStatus: (s) => phase(s === 'loading models' ? 'loading the person models…' : 'following the person…'),
      onFrame: async (rec) => {
        const done = (rec.i - st.start) / span;
        const eta = drawn ? ((performance.now() - t0) / 1000) * (1 - done) / Math.max(done, 1e-3) : 0;
        progress(done, Math.round(100 * done) + '%' + (eta > 3 ? ' · about ' + Math.ceil(eta / 60) + ' min left' : ''));
        if ((rec.i - st.start) % st.every) return;
        const dur = Math.min(st.every, st.end - rec.i + 1) / st.meta.fps;
        wx().drawImage(st.src.v, 0, 0, st.W, st.H);
        const bmp = await createImageBitmap(work);
        if (!rec.c) { // person not found on this frame
          st.frames.push({ i: rec.i, t: rec.t, dur, missing: true }); timeline(); return;
        }
        phase('1 · depth of the whole frame  ·  ' + rec.t.toFixed(2) + ' s');
        const dP = core.estimateDepth(work);
        const d = anim ? await scanWhile(dP, bmp) : await dP;
        const m = core.refineMask(core.maskFromOutline(rec.c, st.scale, st.W, st.H), d, st.W, st.H);
        const dep = new Uint8Array(d.length); let area = 0;
        for (let k = 0; k < d.length; k++) { dep[k] = Math.round(d[k] * 255); area += m[k]; }
        const f = { i: rec.i, t: rec.t, dur, W: st.W, H: st.H, mask: m, depth: dep, area };
        f.change = core.changeBetween(last, f, st.W, st.H); last = f;
        st.frames.push(f); drawn++;
        const full = await createImageBitmap(draw.fullDepthImage(d, st.W, st.H));
        if (anim) {
          await animate(380, (a) => { // the depth map sweeps in over the picture
            lx.drawImage(bmp, 0, 0); const h = Math.round(a * st.H);
            if (h) lx.drawImage(full, 0, 0, st.W, h, 0, 0, st.W, h);
          });
          await sleep(160);
          phase('2 · the person extracted from the depth map  ·  ' + rec.t.toFixed(2) + ' s');
          const out = outsideLayer(m, st.W, st.H);
          await animate(420, (a) => { lx.drawImage(full, 0, 0); lx.globalAlpha = a; lx.drawImage(out, 0, 0); lx.globalAlpha = 1; });
          await sleep(160);
        } else {
          lx.drawImage(full, 0, 0); lx.drawImage(outsideLayer(m, st.W, st.H), 0, 0);
          phase('person extracted  ·  ' + rec.t.toFixed(2) + ' s');
        }
        addToStrip(f); timeline();
      },
    }));
  } catch (e) {
    console.error(e); phase(''); $('#run-title').textContent = 'Stopped by an error: ' + e.message;
  }
  st.running = false; $('#stop').disabled = true;
  if (st.frames.some((f) => !f.missing)) finish();
  else { $('#run-title').textContent = st.stop ? 'Stopped before the first drawing.' : 'The person was not found.'; }
}
$('#stop').addEventListener('click', () => { st.stop = true; $('#stop').disabled = true; $('#run-title').textContent = 'Stopping…'; });

// ------------------------------------------------------------------ timeline
const tl = $('#tl'), tip = $('#tl-tip');
let bars = [];
function timeline() {
  const fr = st.frames, valid = fr.filter((f) => !f.missing);
  $('#tl-body').innerHTML = fr.map((f, k) => f.missing
    ? `<tr><td>${k + 1}</td><td>${f.i}</td><td>${f.t.toFixed(2)}</td><td>${f.dur.toFixed(2)}</td><td colspan="6" class="muted">person not found</td></tr>`
    : `<tr><td>${k + 1}</td><td>${f.i}</td><td>${f.t.toFixed(2)}</td><td>${f.dur.toFixed(2)}</td><td>${(100 * f.area / (f.W * f.H)).toFixed(2)}</td>` +
      (f.change ? `<td><strong>${f.change.change.toFixed(1)}</strong></td><td>${f.change.gained.toFixed(1)}</td><td>${f.change.lost.toFixed(1)}</td><td>${f.change.depthMoved.toFixed(1)}</td><td>${f.change.areaChange >= 0 ? '+' : ''}${f.change.areaChange.toFixed(1)}</td>`
        : '<td>–</td><td>–</td><td>–</td><td>–</td><td>–</td>') + '</tr>').join('');
  // chart
  const r = tl.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  tl.width = Math.max(1, r.width * dpr); tl.height = Math.max(1, r.height * dpr);
  const x = tl.getContext('2d'); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, r.width, r.height);
  const css = getComputedStyle(document.documentElement), ink = css.getPropertyValue('--ink').trim(), muted = css.getPropertyValue('--muted').trim(), line = css.getPropertyValue('--line').trim();
  const L = 44, R = 10, T = 10, B = 26, w = r.width - L - R, h = r.height - T - B;
  const t0 = st.start / st.meta.fps, t1 = (st.end + 1) / st.meta.fps, sx = (t) => L + (t - t0) / Math.max(t1 - t0, 1e-6) * w;
  const top = Math.max(10, Math.ceil(Math.max(0, ...valid.map((f) => f.change?.change || 0)) / 10) * 10), sy = (v) => T + h - v / top * h;
  x.font = '11px system-ui'; x.fillStyle = muted; x.strokeStyle = line; x.lineWidth = 1;
  for (let v = 0; v <= top; v += top / 4) { x.beginPath(); x.moveTo(L, sy(v) + 0.5); x.lineTo(L + w, sy(v) + 0.5); x.stroke(); x.fillText(Math.round(v) + ' %', 4, sy(v) + 4); }
  const stepS = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300].find((s) => (t1 - t0) / s <= 12) || 600;
  for (let t = Math.ceil(t0 / stepS) * stepS; t <= t1; t += stepS) x.fillText(t.toFixed(stepS < 1 ? 1 : 0) + ' s', sx(t) - 8, T + h + 16);
  bars = [];
  for (const f of fr) {
    const bx = sx(f.t), bw = Math.max(1, sx(f.t + f.dur) - bx - 1);
    if (f.missing) { x.fillStyle = line; x.fillRect(bx, T + h - 3, bw, 3); continue; }
    const v = f.change ? f.change.change : 0, by = sy(v);
    const c = Math.round(Math.min(1, v / Math.max(top, 1)) * 200 + 40) * 3;
    x.fillStyle = `rgb(${core.INFERNO[c]},${core.INFERNO[c + 1]},${core.INFERNO[c + 2]})`;
    x.fillRect(bx, by, bw, T + h - by || 1);
    bars.push({ x0: bx, x1: bx + bw, f });
  }
  x.fillStyle = ink; x.strokeStyle = ink; x.beginPath(); x.moveTo(L, T + h + 0.5); x.lineTo(L + w, T + h + 0.5); x.stroke();
}
tl.addEventListener('mousemove', (e) => {
  const r = tl.getBoundingClientRect(), mx = e.clientX - r.left, b = bars.find((q) => mx >= q.x0 - 1 && mx <= q.x1 + 1);
  if (!b) { tip.hidden = true; return; }
  const f = b.f, c = f.change;
  tip.innerHTML = `<strong>${f.t.toFixed(2)} s</strong> · frame ${f.i} · lasts ${f.dur.toFixed(2)} s<br>` +
    (c ? `change ${c.change.toFixed(1)} % (gained ${c.gained.toFixed(1)}, lost ${c.lost.toFixed(1)}, depth moved ${c.depthMoved.toFixed(1)})<br>area ${c.areaChange >= 0 ? '+' : ''}${c.areaChange.toFixed(1)} %` : 'first drawing');
  tip.hidden = false; tip.style.left = Math.min(mx + 12, r.width - 260) + 'px'; tip.style.top = '8px';
});
tl.addEventListener('mouseleave', () => { tip.hidden = true; });
addEventListener('resize', () => { if (st.frames.length) timeline(); });

// ------------------------------------------------------------------ 4 results
const OPAC = [5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 100];
$('#opacity').innerHTML = OPAC.map((v) => `<option value="${v}"${v === 15 ? ' selected' : ''}>${v} %</option>`).join('');
const valid = () => st.frames.filter((f) => !f.missing);
function current() {
  const fr = valid(); st.win = st.win || draw.sharedWindow(fr);
  if (st.out === 'overlay') return draw.overlay(fr, st.win, +$('#opacity').value / 100, 1400);
  return draw.grid(fr, st.out, st.win, 300);
}
function showOut() {
  document.querySelectorAll('.out-pick button').forEach((b) => b.classList.toggle('sel', b.dataset.k === st.out));
  $('#opacity-wrap').hidden = st.out !== 'overlay';
  const c = current(), oc = $('#out-canvas'); oc.width = c.width; oc.height = c.height; oc.getContext('2d').drawImage(c, 0, 0);
}
document.querySelectorAll('.out-pick button').forEach((b) => b.addEventListener('click', () => { st.out = b.dataset.k; showOut(); }));
$('#opacity').addEventListener('change', showOut);
function finish() {
  $('#run-title').textContent = (st.stop ? 'Stopped: ' : 'Done: ') + valid().length + ' drawings';
  progress(1, st.stop ? 'stopped' : 'done'); phase('');
  $('#s-done').hidden = false; document.querySelectorAll('.steps span').forEach((s) => s.classList.toggle('on', s.dataset.step === 'done'));
  showOut(); timeline(); $('#s-done').scrollIntoView({ behavior: 'smooth' });
}
const NAMES = { depth: 'grid_depth', silhouette: 'grid_black_area', pair: 'grid_depth_and_black_area' };
const base = () => (st.meta?.name || 'video').replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_');
function save(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); }
const outName = () => st.out === 'overlay' ? `overlay_depth_${$('#opacity').value}pct.png` : NAMES[st.out] + '.png';
$('#dl-this').addEventListener('click', async () => save(await draw.pngBlob(current()), base() + '_' + outName()));
function csv() {
  const rows = [['drawing', 'frame', 'time_s', 'duration_s', 'area_pct_of_picture', 'change_pct', 'gained_pct', 'lost_pct', 'depth_moved_pct', 'area_change_pct']];
  st.frames.forEach((f, k) => rows.push(f.missing ? [k + 1, f.i, f.t.toFixed(3), f.dur.toFixed(3), '', '', '', '', '', '']
    : [k + 1, f.i, f.t.toFixed(3), f.dur.toFixed(3), (100 * f.area / (f.W * f.H)).toFixed(3),
       ...(f.change ? ['change', 'gained', 'lost', 'depthMoved', 'areaChange'].map((q) => f.change[q].toFixed(2)) : ['', '', '', '', ''])]));
  return rows.map((r) => r.join(',')).join('\n') + '\n';
}
$('#dl-csv').addEventListener('click', () => save(new Blob([csv()], { type: 'text/csv' }), base() + '_timeline.csv'));
async function frameFiles(files, busy) {
  const fr = valid();
  for (let k = 0; k < fr.length; k++) {
    const f = fr[k], win = draw.sharedWindow([f]), n = 'frames/f' + String(f.i).padStart(5, '0') + '_';
    for (const kind of ['depth', 'silhouette', 'pair']) {
      const b = await draw.pngBlob(draw.tile(f, kind, win, 640));
      files.push({ name: n + (kind === 'silhouette' ? 'black_area' : kind === 'pair' ? 'depth_and_black_area' : 'depth') + '.png', data: new Uint8Array(await b.arrayBuffer()) });
    }
    busy(k + 1, fr.length);
  }
}
async function zipButton(btn, fill, name) {
  const label = btn.textContent; btn.disabled = true;
  try {
    const files = []; await fill(files, (a, b) => { btn.textContent = `Preparing ${a}/${b}…`; });
    save(await makeZip(files), name);
  } finally { btn.disabled = false; btn.textContent = label; }
}
$('#dl-frames').addEventListener('click', (e) => zipButton(e.currentTarget, frameFiles, base() + '_frames.zip'));
$('#dl-all').addEventListener('click', (e) => zipButton(e.currentTarget, async (files, busy) => {
  const fr = valid(), win = st.win || draw.sharedWindow(fr);
  for (const k of ['depth', 'silhouette', 'pair']) files.push({ name: NAMES[k] + '.png', data: new Uint8Array(await (await draw.pngBlob(draw.grid(fr, k, win, 300))).arrayBuffer()) });
  for (const o of [10, 15, 20, 30]) files.push({ name: `overlay_depth_${o}pct.png`, data: new Uint8Array(await (await draw.pngBlob(draw.overlay(fr, win, o / 100, 1400))).arrayBuffer()) });
  files.push({ name: 'timeline.csv', data: csv() });
  await frameFiles(files, busy);
}, base() + '_depth_study.zip'));
$('#again').addEventListener('click', () => { step('pick'); drawPick(); });
