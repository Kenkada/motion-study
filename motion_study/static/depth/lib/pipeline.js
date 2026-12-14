// Author: Pranjal Singh Sesodia
// pipeline.js - figure_sketch.run in the browser, step by step: people pass, the subject's track,
// joints around every sketch frame, then per sketch frame the depth map, the exact mask (SAM 2.1)
// and the clean-up; finally the shot windows, tiles and grids. Same models and steps as the
// desktop version; nothing leaves this computer.

import { loadCV, session } from './runtime.js';
import * as TR from './track.js';
import * as PO from './pose.js';
import { refineFrame } from './sam.js';
import { depthMap } from './depth.js';
import * as FG from './figure.js';
import { grid, fmt2 } from './sheets.js';
import { changeBetween, areaPct } from './change.js';

const abort = (signal) => { if (signal?.aborted) throw new DOMException('stopped', 'AbortError'); };

// the models each stage needs, for downloading ahead with progress
export const STAGE_MODELS = { people: ['yolox'], study: ['rtmw', 'samEnc', 'samDecMulti', 'samDecSingle', 'depth'] };
export async function prepare(names, onProgress) {
  for (const n of names) await session(n, (got, total) => onProgress?.(n, got, total));
}

// 1 - every person in the video
export async function peoplePass(video, opts) {
  const cv = await loadCV();
  const T = await TR.detectTrack(cv, video, opts);
  return { T, people: TR.people(T) };
}

// 2 - the subject: joints, exact masks, depth. onFrame(event) drives the live view:
//   {kind: 'frame', f, bgr} the picture, {kind: 'depth', f, depth} the whole depth map,
//   {kind: 'person', rec} the person cut out (rec.mask960, rec.depth960, ...).
export async function study(video, T, tid, { every = 20, signal, onStage, onFrame } = {}) {
  const cv = await loadCV();
  const link = TR.linkSubject(T, tid), D = TR.loadSubject(cv, T, link), meta = D.meta, n = meta.N;
  const cand = TR.candidates(D, every);
  const near = [...new Set(cand.flatMap((i) => [-3, -2, -1, 0, 1, 2, 3].map((d) => i + d)))]
    .filter((j) => j >= 0 && j < n && D.boxes[j] && cand.some((i) => Math.abs(i - j) <= 3 && D.shot[i] === D.shot[j]))
    .sort((a, b) => a - b);
  // joints on every frame near a sketch frame, then the same checks and smoothing as load()
  const wbs = new Map(), ext = new Map(); let k = 0;
  for await (const { f, bgr } of video.read(near)) {
    abort(signal);
    const r = await PO.poseFrame({ bgr, W: video.W, H: video.H }, Float32Array.from(D.boxes[f]));
    wbs.set(f, r.wb); ext.set(f, r.ext);
    onStage?.('pose', ++k / near.length, `body and hand joints ${k}/${near.length}`);
  }
  const A = PO.rtmwToMp(wbs, n), have = A.map((P) => P.some((x, q) => q % 3 === 0 && Number.isFinite(x)));
  const KS = PO.smoothKps(PO.temporalCheck(A, D.shot, have), D.shot);
  // per sketch frame: depth of the whole picture, the exact mask, the clean-up
  const recs = new Map(); let prev = null; k = 0;
  const shotEnd = new Map(); D.shot.forEach((s, i) => shotEnd.set(s, i));
  for await (const { f, bgr } of video.read(cand)) {
    abort(signal);
    await onFrame?.({ kind: 'frame', f, bgr });
    const depth = await depthMap(cv, bgr, meta.W, meta.H);
    await onFrame?.({ kind: 'depth', f, depth });
    abort(signal);
    const img = new cv.Mat(meta.H, meta.W, cv.CV_8UC3); img.data.set(bgr);
    let sam;
    try { sam = await refineFrame(cv, img, bgr, KS[f], D.boxes[f], ext.get(f), D.others.get(f)); } finally { img.delete(); }
    const body = FG.bodyMask(cv, sam, KS[f], meta.H, meta.W, { full: true, holes: true, solid: true });
    const fig = FG.figure(cv, sam, KS[f], meta, body);
    const holes = FG.packMask(body.holes, meta.H, meta.W);
    const nextC = cand.find((j) => j > f && D.shot[j] === D.shot[f]);
    const rec = {
      f, t: f / meta.fps, shot: D.shot[f], S: body.S, holes, depth: FG.packDepth(depth, holes),
      dur: ((nextC ?? shotEnd.get(D.shot[f]) + 1) - f) / meta.fps,
      cloud: fig ? FG.packMask(fig.cloud, meta.SH, meta.SW) : null, small: fig?.small ?? null, area: fig?.area ?? 0,
      mask960: FG.shrink(cv, body.holes, meta.H, meta.W, depth.w, depth.h), depth960: depth.data, W960: depth.w, H960: depth.h,
    };
    rec.areaPct = areaPct(rec);
    rec.change = prev && prev.shot === rec.shot ? changeBetween(prev, rec) : null;
    recs.set(f, rec);
    await onFrame?.({ kind: 'person', f, rec, depth });
    if (prev) { prev.depth960 = null; prev.mask960 = null; } // only the latest is needed for the next change
    prev = rec;
    onStage?.('frames', ++k / cand.length, `sketch frames ${k}/${cand.length}`);
  }
  if (prev) { prev.depth960 = null; prev.mask960 = null; }
  return { D, meta, cand, recs, subject: tid };
}

// 3 - render (figure_sketch.render without the charcoal sketches): shot windows and 360 px tiles
export function render(res, { change = 0 } = {}) {
  return loadCV().then((cv) => {
    const { D, meta, cand, recs } = res, fps = meta.fps;
    const figs = new Map(); for (const i of cand) { const r = recs.get(i); if (r?.cloud) figs.set(i, { small: r.small }); }
    const sel = FG.pickFrames(cand, (i) => D.shot[i], figs, change);
    const tiles = [], shots = {};
    for (const [s, idxs] of sel) {
      const win = FG.shotWindow(idxs.map((i) => FG.unpackMask(recs.get(i).cloud)), meta);
      if (!win) continue;
      for (const i of idxs) {
        const r = recs.get(i), T = FG.drawCrisp(cv, { holes: FG.unpackMask(r.holes), S: r.S }, meta, { size: 360, lineW: 1.6, window: win, depth: FG.unpackDepth(r.depth) });
        if (T) tiles.push({ s, f: i, T });
      }
      const fr = idxs;
      shots[s] = { frames: fr, seconds: fr.map((f) => Number(fmt2(f / fps))), start: D.shot.indexOf(s), end: D.shot.lastIndexOf(s), window: win };
    }
    const multi = new Set(tiles.map((t) => t.s)).size > 1, grids = {};
    for (const style of ['silhouette', 'line', 'cloud', 'depth', 'pair']) {
      const cells = tiles.filter((t) => t.T[style]).map((t) => ({
        img: t.T[style], w: style === 'pair' ? 720 : 360, h: 360, ch: style === 'depth' || style === 'pair' ? 3 : 1,
        label: `${fmt2(t.f / fps)} s  f${t.f}` + (multi ? `  shot ${t.s}` : ''),
      }));
      if (cells.length) grids[style] = grid(cv, cells);
    }
    return { sel, shots, tiles, grids, selection: { every: null, change, upper: false, fps, shots } };
  });
}

// one frame's own drawings at 640 px, as the desktop version's frames/ folder
export async function frameTiles(res, f) {
  const cv = await loadCV(), r = res.recs.get(f);
  return FG.drawCrisp(cv, { holes: FG.unpackMask(r.holes), S: r.S }, res.meta, { size: 640, depth: FG.unpackDepth(r.depth) });
}
