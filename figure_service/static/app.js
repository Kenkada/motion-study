// Author: Pranjal Singh Sesodia
'use strict';
// Figure Sketch front end. A job id in the address (#job=...) survives a reload.
const $ = (s) => document.querySelector(s);
const TOKEN = new URLSearchParams(location.search).get('token') || '';
const api = (p) => 'api/' + p + (TOKEN ? (p.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(TOKEN) : '');
let job = null, poll = null, chosen = null, style = 'silhouette';

const show = (id, on = true) => { $(id).hidden = !on; };
function setMsg(el, text, bad = false) { el.textContent = text; el.classList.toggle('bad', bad); }

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || ('Request failed (' + r.status + ')'));
  return j;
}

// ---------------------------------------------------------------- upload
const drop = $('#drop'), file = $('#file');
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } });
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => { if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
file.addEventListener('change', () => { if (file.files[0]) upload(file.files[0]); });

function upload(f) {
  const fd = new FormData(); fd.append('video', f);
  const x = new XMLHttpRequest(); x.open('POST', api('jobs'));
  show('#up-bar'); setMsg($('#up-msg'), 'Uploading ' + f.name + ' …');
  x.upload.onprogress = (e) => { if (e.lengthComputable) $('#up-bar > div').style.width = (100 * e.loaded / e.total) + '%'; };
  x.onload = () => {
    let j = {}; try { j = JSON.parse(x.responseText); } catch (e) { /* ignore */ }
    if (x.status !== 200) { setMsg($('#up-msg'), j.detail || 'Upload failed.', true); return; }
    setMsg($('#up-msg'), f.name + ': ' + j.info.seconds + ' s, ' + j.info.width + '×' + j.info.height);
    openJob(j.id);
  };
  x.onerror = () => setMsg($('#up-msg'), 'Upload failed. Check the connection and try again.', true);
  x.send(fd);
}

// ---------------------------------------------------------------- job polling
function openJob(id) {
  if (job && job.id !== id) { job = null; ['#s-status', '#s-people', '#s-options', '#s-results'].forEach(k => $(k) && show(k, false)); }
  history.replaceState(null, '', location.pathname + location.search + '#job=' + id);
  clearInterval(poll); poll = setInterval(refresh, 1500); refresh(id);
}
async function refresh(id) {
  const jid = id || (job && job.id); if (!jid) return;
  try { job = await getJSON(api('jobs/' + jid)); } catch (e) {
    clearInterval(poll); setMsg($('#up-msg'), e.message, true); history.replaceState(null, '', location.pathname + location.search); return;
  }
  const busy = ['queued', 'finding_people', 'running'].includes(job.status);
  show('#s-status', busy || job.status === 'error' || job.status === 'stopped');
  show('#stop', busy); $('#stop').disabled = /stopping/.test(job.message || '');
  show('#restart', job.status === 'stopped');
  if (job.status === 'stopped') { $('#st-title').textContent = 'Stopped'; setMsg($('#st-msg'), 'Finding people was stopped.'); clearInterval(poll); }
  if (busy) {
    $('#st-title').textContent = job.status === 'running' ? 'Making the drawings' : job.status === 'queued' ? 'Waiting' : 'Finding people';
    $('#st-bar').style.width = Math.round(100 * (job.progress || 0)) + '%';
    setMsg($('#st-msg'), job.message + (job.ahead ? ' (' + job.ahead + ' ahead)' : ''));
  }
  if (job.status === 'error') { $('#st-title').textContent = 'Something went wrong'; setMsg($('#st-msg'), job.message, true); clearInterval(poll); }
  if (job.status === 'choose_subject' || job.status === 'done') {
    clearInterval(poll); renderPeople();
    if (job.status === 'choose_subject' && job.stopped) {
      show('#s-options'); setMsg($('#run-msg'), 'Stopped. Frames already finished are kept: press "Make the drawings" to continue, or change the options first.');
    }
    if (job.status === 'done') renderResults();
  }
}

// ---------------------------------------------------------------- choosing the person
function renderPeople() {
  show('#s-people'); const box = $('#people');
  if (box.dataset.job !== job.id) {
    box.dataset.job = job.id; box.innerHTML = '';
    for (const p of job.people) {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'person'; b.setAttribute('aria-pressed', 'false'); b.dataset.id = p.id;
      const s_ = p.seen / job.info.fps, secs = s_ < 1 ? 'under 1' : s_.toFixed(0);
      b.innerHTML = '<img alt="Person ' + p.id + '" loading="lazy"><span>Person ' + p.id + ' <small>· seen ' + secs + ' s</small></span>';
      b.querySelector('img').src = api('jobs/' + job.id + '/people/' + p.id + '.jpg');
      b.addEventListener('click', () => choose(p.id));
      box.appendChild(b);
    }
    const r = $('#frame-n'); r.max = job.info.frames - 1; r.value = job.people[0] ? job.people[0].frame : 0; loadFrame();
  }
  const pre = job.options ? job.options.subject : (job.people.length === 1 ? job.people[0].id : null);
  if (pre !== null && chosen === null) choose(pre);
}
function choose(id) {
  chosen = id;
  document.querySelectorAll('.person').forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.id === id)));
  show('#s-options'); $('#chosen').textContent = 'Following person ' + id + '.';
  if (job.options) { $('#every').value = String(job.options.every); $('#change').value = job.options.change; $('#upper').checked = job.options.upper; $('#dark').checked = job.options.dark; }
  everyHint();
}
let frameTimer = null;
$('#frame-n').addEventListener('input', () => { clearTimeout(frameTimer); frameTimer = setTimeout(loadFrame, 150); });
async function loadFrame() {
  const n = +$('#frame-n').value; $('#frame-t').textContent = (n / job.info.fps).toFixed(1) + ' s';
  const img = $('#frame-img'); img.src = api('jobs/' + job.id + '/frame/' + n + '.jpg');
  const boxes = await getJSON(api('jobs/' + job.id + '/boxes/' + n)).catch(() => []);
  const wrap = $('#frame-boxes'); wrap.innerHTML = '';
  const place = () => {
    const s = img.clientWidth / job.info.width;
    wrap.innerHTML = '';
    for (const b of boxes) {
      const d = document.createElement('div'); d.className = 'fbox'; d.title = 'Person ' + b.id;
      Object.assign(d.style, { left: b.box[0] * s + 'px', top: b.box[1] * s + 'px', width: (b.box[2] - b.box[0]) * s + 'px', height: (b.box[3] - b.box[1]) * s + 'px' });
      d.innerHTML = '<b>' + b.id + '</b>'; d.addEventListener('click', () => choose(b.id)); wrap.appendChild(d);
    }
  };
  if (img.complete && img.naturalWidth) place(); else img.onload = place;
}
function everyHint() { if (job) $('#every-s').textContent = '(every ' + (+$('#every').value / job.info.fps).toFixed(2) + ' s)'; }
$('#every').addEventListener('change', everyHint);

$('#go').addEventListener('click', async () => {
  if (chosen === null) return;
  $('#go').disabled = true; setMsg($('#run-msg'), '');
  try {
    job = await getJSON(api('jobs/' + job.id + '/run'), { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ subject: chosen, every: +$('#every').value, change: +$('#change').value || 0, upper: $('#upper').checked, dark: $('#dark').checked }) });
    show('#s-results', false); openJob(job.id);
  } catch (e) { setMsg($('#st-msg'), e.message, true); show('#s-status'); }
  $('#go').disabled = false;
});

// ---------------------------------------------------------------- results
document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => {
  style = b.dataset.k; document.querySelectorAll('.seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); renderResults();
}));
function renderResults() {
  const r = job.result; if (!r) return;
  show('#s-results'); $('#zip').href = api('jobs/' + job.id + '/download.zip');
  const names = { silhouette: 'silhouette', line: 'outline', cloud: 'area covered', charcoal: 'charcoal', depth: 'depth', pair: 'silhouette + depth' };
  const base = (job.name || 'video').replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_');
  $('#dl-style').textContent = '· ' + names[style] + ' style';
  const g = (r.grids || {})[style]; show('#dl-grid', !!g);
  if (g) { $('#dl-grid').href = api('jobs/' + job.id + '/files/' + g); $('#dl-grid').download = base + '_grid_' + style + '.png'; }
  $('#dl-each').href = api('jobs/' + job.id + '/download.zip?style=' + style);
  const ov = $('#dl-overlap'); ov.innerHTML = '';
  const ovn = { sketch: 'Overlap: outlines', cloud: 'Overlap: area covered', both: 'Overlap: both' };
  for (const s of r.shots) for (const k of ['sketch', 'cloud', 'both']) if (s.sheets[k]) {
    const a = document.createElement('a'); a.className = 'btn'; a.href = api('jobs/' + job.id + '/files/' + s.sheets[k]);
    a.download = base + '_' + k + (r.shots.length > 1 ? '_shot' + (s.shot + 1) : '') + '.png';
    a.textContent = ovn[k] + (r.shots.length > 1 ? ' (shot ' + (s.shot + 1) + ')' : '') + ' (PNG)'; ov.appendChild(a);
  }
  const root = $('#shots'); root.innerHTML = '';
  if (!r.shots.length) { root.innerHTML = '<p class="msg">No drawings: the person was not found clearly enough in the chosen frames.</p>'; return; }
  const multi = r.shots.length > 1;
  for (const s of r.shots) {
    const sec = document.createElement('div'); sec.className = 'shot';
    let h = '<h3>' + (multi ? 'Camera shot ' + (s.shot + 1) + ' · ' : '') + s.frames.length + ' drawings</h3><div class="sheets">';
    const sn = { sketch: 'All outlines together', cloud: 'Area covered over time', both: 'Both' };
    for (const k of ['sketch', 'cloud', 'both']) if (s.sheets[k]) h += '<figure><img loading="lazy" alt="' + sn[k] + '" src="' + api('jobs/' + job.id + '/files/' + s.sheets[k]) + '"><figcaption>' + sn[k] + '</figcaption></figure>';
    h += '</div><div class="frames' + (style === 'pair' ? ' wide' : '') + '">';
    for (const f of s.frames) {
      const p = f.files[style]; if (!p) continue;
      h += '<figure><img loading="lazy" alt="Frame ' + f.frame + '" src="' + api('jobs/' + job.id + '/files/' + p) + '"><figcaption>' + f.t.toFixed(2) + ' s · frame ' + f.frame + '</figcaption></figure>';
    }
    sec.innerHTML = h + '</div>'; root.appendChild(sec);
  }
}
$('#again').addEventListener('click', () => { show('#s-options'); $('#s-options').scrollIntoView({ behavior: 'smooth' }); });
$('#del').addEventListener('click', async () => {
  if (!confirm('Delete the uploaded video and all results now? This cannot be undone.')) return;
  try { await getJSON(api('jobs/' + job.id), { method: 'DELETE' }); location.hash = ''; location.reload(); } catch (e) { alert(e.message); }
});

// resume a job from the address
function fromHash() { const m = location.hash.match(/job=([a-f0-9]{16})/); if (m && (!job || job.id !== m[1])) openJob(m[1]); }
window.addEventListener('hashchange', fromHash); fromHash();

// ---------------------------------------------------------------- stopping
$('#stop').addEventListener('click', async () => {
  if (!job) return;
  $('#stop').disabled = true;
  try { job = await getJSON(api('jobs/' + job.id + '/stop'), { method: 'POST' }); setMsg($('#st-msg'), 'Stopping…'); refresh(); }
  catch (e) { setMsg($('#st-msg'), e.message, true); $('#stop').disabled = false; }
});
$('#restart').addEventListener('click', async () => {
  if (!job) return;
  try { job = await getJSON(api('jobs/' + job.id + '/people'), { method: 'POST' }); openJob(job.id); }
  catch (e) { setMsg($('#st-msg'), e.message, true); }
});
