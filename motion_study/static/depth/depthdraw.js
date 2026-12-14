// Author: Pranjal Singh Sesodia
// depthdraw.js - images made from the per-frame results: the person's depth (inferno on black),
// the area covered (black on white), both side by side, grids, and all depth images overlaid.
import { INFERNO } from './depthcore.js';

// Whole picture in depth colours (for the live view).
export function fullDepthImage(d, W, H) {
  const im = new ImageData(W, H), a = im.data;
  for (let k = 0; k < d.length; k++) {
    const v = Math.round(d[k] * 255) * 3;
    a[k * 4] = INFERNO[v]; a[k * 4 + 1] = INFERNO[v + 1]; a[k * 4 + 2] = INFERNO[v + 2]; a[k * 4 + 3] = 255;
  }
  return im;
}

// Person layers at the working size, transparent outside the person; cached on the frame record.
function layer(f, kind) {
  const key = '_' + kind;
  if (f[key]) return f[key];
  const { W, H } = f, im = new ImageData(W, H), a = im.data;
  for (let k = 0; k < f.mask.length; k++) {
    if (!f.mask[k]) continue;
    if (kind === 'depth') { const v = f.depth[k] * 3; a[k * 4] = INFERNO[v]; a[k * 4 + 1] = INFERNO[v + 1]; a[k * 4 + 2] = INFERNO[v + 2]; }
    a[k * 4 + 3] = 255; // silhouette: black
  }
  const c = new OffscreenCanvas(W, H); c.getContext('2d').putImageData(im, 0, 0);
  return (f[key] = c);
}

// One square window for all frames (positions and sizes compare between drawings).
export function sharedWindow(frames) {
  let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1;
  for (const f of frames) for (let k = 0; k < f.mask.length; k++) if (f.mask[k]) {
    const x = k % f.W, y = (k / f.W) | 0;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return { x: 0, y: 0, side: 1 };
  const side = Math.max(x1 - x0, y1 - y0) * 1.16 + 8;
  return { x: (x0 + x1) / 2 - side / 2, y: (y0 + y1) / 2 - side / 2, side };
}

// One drawing. kind: 'silhouette' (black area on white), 'depth' (depth on black), 'pair' (both).
export function tile(f, kind, win, size) {
  const c = new OffscreenCanvas(kind === 'pair' ? size * 2 : size, size), x = c.getContext('2d');
  const put = (k, dx, bg) => {
    x.fillStyle = bg; x.fillRect(dx, 0, size, size);
    x.drawImage(layer(f, k), win.x, win.y, win.side, win.side, dx, 0, size, size);
  };
  if (kind === 'silhouette') put('silhouette', 0, '#fff');
  else if (kind === 'depth') put('depth', 0, '#000');
  else { put('silhouette', 0, '#fff'); put('depth', size, '#000'); }
  return c;
}

// All drawings on one sheet, in time order, captioned with time and frame.
export function grid(frames, kind, win, size = 300) {
  const tw = kind === 'pair' ? size * 2 : size, cap = 26, gap = 8, n = frames.length;
  const cols = Math.max(1, Math.min(n, Math.ceil(Math.sqrt(n * 1.6 * size / tw)) || 1, kind === 'pair' ? 6 : 10));
  const rows = Math.ceil(n / cols);
  const c = new OffscreenCanvas(cols * (tw + gap) + gap, rows * (size + cap + gap) + gap), x = c.getContext('2d');
  x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height);
  x.font = '14px system-ui, sans-serif'; x.textBaseline = 'middle';
  frames.forEach((f, k) => {
    const r = Math.floor(k / cols), q = k % cols, px = gap + q * (tw + gap), py = gap + r * (size + cap + gap);
    x.drawImage(tile(f, kind, win, size), px, py);
    x.strokeStyle = '#ccc'; x.strokeRect(px + 0.5, py + 0.5, tw - 1, size - 1);
    x.fillStyle = '#333'; x.fillText(f.t.toFixed(2) + ' s   f' + f.i, px + 4, py + size + cap / 2);
  });
  return c;
}

// Every depth image laid over one another at the given opacity (0.05 - 1), on black.
// Areas the person keeps coming back to build up brighter.
export function overlay(frames, win, opacity, size = 1200) {
  const c = new OffscreenCanvas(size, size), x = c.getContext('2d');
  x.fillStyle = '#000'; x.fillRect(0, 0, size, size);
  x.globalAlpha = opacity;
  for (const f of frames) x.drawImage(layer(f, 'depth'), win.x, win.y, win.side, win.side, 0, 0, size, size);
  x.globalAlpha = 1;
  return c;
}

export async function pngBlob(c) {
  return c.convertToBlob ? c.convertToBlob({ type: 'image/png' }) : new Promise((r) => c.toBlob(r, 'image/png'));
}
