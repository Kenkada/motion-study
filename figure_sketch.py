# Author: Pranjal Singh Sesodia
"""figure_sketch - clean figure-drawing outlines and a body "cloud" from a video of one person,
for time-and-motion study.

    python figure_sketch.py VIDEO [VIDEO ...] [--every 20] [--change 0] [--upper] [--dark]

For every camera shot in the video it writes, into VIDEO_sketches/:
  sketch_shotN.png  the outer outline of the person every N frames, all overlapped
  cloud_shotN.png   the area the person covered at those frames, darker where covered more often
  both_shotN.png    the two together
  frames/           per sketched frame: fNNNNN_silhouette / _line / _cloud / _charcoal .png, and
                    _depth (the person's relative depth, inferno colours, rest black) / _pair
                    (silhouette and depth side by side)
  selection.json    which frames were drawn, with their times

Controls (everything else is decided automatically):
  --every N     draw every N frames (20, 40, 60 ...). Default 20.
  --change X    skip a frame unless the silhouette changed by at least X % since the last one
                drawn (max of area gained and area lost, over the previous area). Default 0 = off.
  --upper       outline only the upper body (head, torso, arms), left open at the hips.
  --dark        white on black instead of black on white.

Pipeline (all free for commercial use, all local, CPU is enough; results are cached next to the
video, so a re-run with another --every or --change only computes what is new):
  1. YOLOX-m HumanArt (OpenMMLab, Apache 2.0) finds people; a ByteTrack-style tracker follows them,
     camera cuts are found and the chosen person is re-linked across breaks by appearance.
  2. RTMW-x whole-body pose (OpenMMLab, Apache 2.0, via rtmlib) gives the body joints around
     every sketch frame; they are checked and smoothed over time.
  3. SAM 2.1 base+ (Meta, Apache 2.0) cuts out the exact person on a close-up crop, prompted by
     the box and joints; body parts it missed (arms, hands, legs, torso) are asked for one by one.
  4. Pieces that are not on the body are dropped, thin things in front of the body are bridged
     (only where the skeleton says a limb is), finger-scale detail is removed.
  5. The drawings, grids and overlap sheets are written.
"""
import argparse, os, json, math, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, 'models')
SAM2_W = os.path.join(MODELS, 'sam2', 'sam2.1_hiera_base_plus.pt')
SAM2_CFG = 'configs/sam2.1/sam2.1_hiera_b+.yaml'
RTMW_W = os.path.join(MODELS, 'rtmw', 'rtmw-x_384x288.onnx')
DET_W = os.path.join(MODELS, 'rtmw', 'yolox_m_humanart.onnx')
DEPTH_W = os.path.join(MODELS, 'depth', 'depth_anything_v2_vits.pth')  # Depth Anything V2 Small (Apache 2.0)
DEPTH_VER = 1  # bump when the depth recipe changes
MASK_VER = 9
CROP_SAM = os.environ.get('FS_CROP_SAM', '1') != '0'  # bump when the mask recipe changes, so cached masks are recomputed
SEG_W = 960  # masks are kept at this width (half of 1080p)

# joint ids (MediaPipe-style numbering; RTMW joints are mapped onto these)
NOSE, LEAR, REAR = 0, 7, 8
LSH, RSH, LEL, REL, LWR, RWR = 11, 12, 13, 14, 15, 16
LPI, RPI, LIN, RIN, LTH, RTH = 17, 18, 19, 20, 21, 22
LHP, RHP = 23, 24


# ============================================================ device ========================
def device():
    try:
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


# ============================================================ people: detect + track =======
def _threads():
    """Threads for the models: FS_THREADS, else 3/4 of the logical CPUs (measured fastest)."""
    return int(os.environ.get('FS_THREADS', 0)) or max(1, (os.cpu_count() or 4) * 3 // 4)


def _fast_session(net, path):
    """Replace rtmlib's ONNX session with one using every graph optimisation and more threads
    (2-3x faster on the CPU than its default)."""
    if device() != 'cpu': return net
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = _threads()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    net.session = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    return net


def _sam_ctx():
    """Half-precision (bfloat16) maths for SAM on CPUs that support it natively: 1.6x faster,
    masks 99.8% identical. FS_BF16=0 turns it off."""
    import contextlib, torch
    if device() != 'cpu' or os.environ.get('FS_BF16', '1') == '0': return contextlib.nullcontext()
    try: ok = torch.ops.mkldnn._is_mkldnn_bf16_supported()
    except Exception: ok = False
    return torch.autocast('cpu', dtype=torch.bfloat16) if ok else contextlib.nullcontext()


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / max(u, 1e-6)


def _appearance(img, b):
    """Colour signature of a person: hue-saturation histogram of the torso area of the box."""
    x0, y0, x1, y1 = b; w, h = x1 - x0, y1 - y0
    c = img[int(max(0, y0 + 0.2 * h)):int(max(1, y0 + 0.6 * h)), int(max(0, x0 + 0.25 * w)):int(max(1, x0 + 0.75 * w))]
    if c.size == 0: return np.zeros(48, np.float32)
    hs = cv2.calcHist([cv2.cvtColor(c, cv2.COLOR_BGR2HSV)], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    return (hs / max(hs.sum(), 1e-6)).astype(np.float32)


def _sim(a, b):
    return 1.0 - float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


class _Tracker:
    """ByteTrack-style: confident detections are matched to predicted track boxes first, weak
    ones only to tracks left over, so a person half hidden behind someone keeps their id."""
    def __init__(self, max_lost):
        self.tracks, self.next_id, self.max_lost = [], 0, max_lost

    def reset(self): self.tracks = []

    def step(self, boxes, scores):
        from scipy.optimize import linear_sum_assignment
        for t in self.tracks: t['pred'] = t['box'] + t['vel']
        out = [None] * len(boxes); free = list(range(len(self.tracks)))
        for lo, hi, thr in ((0.5, 9, 0.3), (0.1, 0.5, 0.5)):
            dets = [k for k in range(len(boxes)) if lo <= scores[k] < hi and out[k] is None]
            if not dets or not free: continue
            C = np.array([[1 - _iou(self.tracks[t]['pred'], boxes[d]) for d in dets] for t in free])
            r, c = linear_sum_assignment(C); used = set()
            for a, b in zip(r, c):
                if C[a, b] > 1 - thr: continue
                t = self.tracks[free[a]]; d = dets[b]
                t['vel'] = 0.6 * t['vel'] + 0.4 * (boxes[d] - t['box']); t['box'] = boxes[d].copy(); t['lost'] = 0
                out[d] = t['id']; used.add(free[a])
            free = [f for f in free if f not in used]
        for k in range(len(boxes)):
            if out[k] is None and scores[k] >= 0.5:
                self.tracks.append(dict(id=self.next_id, box=boxes[k].copy(), vel=np.zeros(4), lost=0))
                out[k] = self.next_id; self.next_id += 1
        for f in free: self.tracks[f]['lost'] += 1; self.tracks[f]['vel'] *= 0.5
        self.tracks = [t for t in self.tracks if t['lost'] <= self.max_lost]
        return out


def detect_track(video, work, progress=None, stride=None):
    """Every person in every frame, with a track id. Saves work/tracks.npz.
    The detector runs on every `stride`-th frame (default: about 15 times a second) and on every
    camera cut; boxes in between are interpolated from the detections either side."""
    from rtmlib import YOLOX
    os.makedirs(work, exist_ok=True)
    det = _fast_session(YOLOX(DET_W if os.path.exists(DET_W) else
                'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip',
                model_input_size=(640, 640), device=device()), DET_W)
    cap = cv2.VideoCapture(video)
    N, fps, W, H = int(cap.get(7)), cap.get(5) or 30.0, int(cap.get(3)), int(cap.get(4))
    if stride is None: stride = int(os.environ.get('FS_DET_STRIDE', 0)) or max(1, int(round(fps / 15)))
    trk = _Tracker(max_lost=max(2, int(fps * 1.5 / stride)))
    rows, apps, thumbs, prev = [], [], [], None; t0 = time.time(); fi = 0; cuts = set(); last_det = -10 ** 9
    while True:
        ok, img = cap.read()
        if not ok: break
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        cut = prev is not None and np.abs(small - prev).mean() > 18
        if cut: trk.reset(); cuts.add(fi)  # camera cut
        prev = small; thumbs.append(small.astype(np.uint8))
        if cut or fi - last_det >= stride:
            b, sc = _yolox(det, img); last_det = fi
            ids = trk.step(b, sc)
            for k, tid in enumerate(ids):
                if tid is None: continue
                rows.append([fi, tid, *b[k], sc[k]]); apps.append(_appearance(img, b[k]))
        fi += 1
        if progress and fi % 25 == 0: progress(fi / max(N, 1), f'finding people {fi}/{N}')
        if fi % 200 == 0: print(f'  people {fi}/{N} ({fi / (time.time() - t0):.1f} fps)', flush=True)
    rows, apps = _fill_between(np.array(rows, np.float32).reshape(-1, 7), np.array(apps, np.float32).reshape(-1, 48), stride, cuts)
    meta = dict(video=os.path.abspath(video), fps=fps, W=W, H=H, N=fi, SW=SEG_W, SH=int(round(H * SEG_W / W)), stride=stride)
    np.savez_compressed(os.path.join(work, 'tracks.npz'), rows=rows, app=apps, thumbs=np.array(thumbs), meta=np.array(json.dumps(meta)))
    return meta


def _fill_between(R, A, stride, cuts):
    """Interpolate each track's box on the frames between two detections (never across a cut)."""
    if stride <= 1 or not len(R): return R, A
    cut_list = np.array(sorted(cuts)) if cuts else np.zeros(0)
    outR, outA = [R], [A]
    for t in np.unique(R[:, 1]):
        k = np.where(R[:, 1] == t)[0]; k = k[np.argsort(R[k, 0])]
        for a, b in zip(k[:-1], k[1:]):
            f0, f1 = int(R[a, 0]), int(R[b, 0])
            if f1 - f0 <= 1 or f1 - f0 > stride: continue
            if len(cut_list) and ((cut_list > f0) & (cut_list <= f1)).any(): continue
            for f in range(f0 + 1, f1):
                w = (f - f0) / (f1 - f0); row = R[a] * (1 - w) + R[b] * w; row[0] = f; row[1] = t
                outR.append(row[None]); outA.append(A[a if w < 0.5 else b][None])
    R = np.concatenate(outR); A = np.concatenate(outA); o = np.lexsort((R[:, 1], R[:, 0]))
    return R[o].astype(np.float32), A[o].astype(np.float32)


def _yolox(det, img):
    """Person boxes and scores from the YOLOX (HumanArt) detector."""
    pre, ratio = det.preprocess(img)
    # decoded here rather than by rtmlib, to keep weak boxes (a half-hidden person) and their scores
    return _yolox_decode(det.inference(pre)[0], det.model_input_size, ratio)


def _yolox_decode(outputs, size, ratio, nms_thr=0.45, score_thr=0.1):
    grids, strides = [], []
    hsizes = [size[0] // s for s in (8, 16, 32)]; wsizes = [size[1] // s for s in (8, 16, 32)]
    for hs, ws, st in zip(hsizes, wsizes, (8, 16, 32)):
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        g = np.stack((xv, yv), 2).reshape(1, -1, 2); grids.append(g); strides.append(np.full((*g.shape[:2], 1), st))
    grids = np.concatenate(grids, 1); strides = np.concatenate(strides, 1)
    o = outputs.copy()
    if o.ndim == 2: o = o[None]
    if o.shape[-1] == 5 or o.shape[-1] == 6:  # end-to-end export: [x0,y0,x1,y1,score(,cls)]
        o = o[0]; keep = o[:, 4] > score_thr
        return (o[keep, :4] / ratio).astype(np.float32), o[keep, 4].astype(np.float32)
    o[..., :2] = (o[..., :2] + grids) * strides; o[..., 2:4] = np.exp(o[..., 2:4]) * strides
    o = o[0]; sc = o[:, 4] * o[:, 5]
    b = np.c_[o[:, 0] - o[:, 2] / 2, o[:, 1] - o[:, 3] / 2, o[:, 0] + o[:, 2] / 2, o[:, 1] + o[:, 3] / 2] / ratio
    keep = sc > score_thr; b, sc = b[keep], sc[keep]
    idx = cv2.dnn.NMSBoxes(np.c_[b[:, :2], b[:, 2:] - b[:, :2]].tolist(), sc.tolist(), score_thr, nms_thr)
    idx = np.array(idx).ravel().astype(int) if len(idx) else np.zeros(0, int)
    return b[idx].astype(np.float32), sc[idx].astype(np.float32)


def _shots(thumbs):
    th = thumbs.astype(np.float32)
    d = np.r_[0, np.abs(np.diff(th, axis=0)).mean(axis=(1, 2))]
    return merge_shots(np.cumsum(d > 18), th)


def _inside(a, b):
    """Share of box a that lies inside box b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


def _part_tracks(R):
    """Tracks that are mostly a part of another person (the detector boxing an arm or the upper
    half of someone it already found): in most of their frames they sit >85% inside a bigger box."""
    by_f = {}
    for row in R: by_f.setdefault(int(row[0]), []).append(row)
    parts = set()
    for tid in np.unique(R[:, 1]).astype(int):
        r = R[R[:, 1] == tid]; hits = 0
        for row in r:
            a = (row[4] - row[2]) * (row[5] - row[3])
            if any(o[1] != tid and (o[4] - o[2]) * (o[5] - o[3]) > 1.5 * a and _inside(row[2:6], o[2:6]) > 0.85 for o in by_f[int(row[0])]): hits += 1
        if hits > 0.6 * len(r): parts.add(int(tid))
    return parts


def people(work):
    """Summary of every track for choosing the subject: id, first/last frame, frames seen,
    a representative frame and box (the largest, most confident view)."""
    z = np.load(os.path.join(work, 'tracks.npz')); R = z['rows']; out = []
    parts = _part_tracks(R)
    for tid in np.unique(R[:, 1]).astype(int):
        r = R[R[:, 1] == tid]
        if len(r) < 5 or int(tid) in parts: continue
        area = (r[:, 4] - r[:, 2]) * (r[:, 5] - r[:, 3]) * r[:, 6]; k = int(area.argmax())
        out.append(dict(id=int(tid), first=int(r[:, 0].min()), last=int(r[:, 0].max()), seen=len(r),
                        frame=int(r[k, 0]), box=[round(float(v), 1) for v in r[k, 2:6]], weight=float(area.sum())))
    return sorted(out, key=lambda p: -p['weight'])


def track_at(work, frame, x, y):
    """The track whose box contains point (x, y) at `frame` (the smallest such box)."""
    R = np.load(os.path.join(work, 'tracks.npz'))['rows']; r = R[R[:, 0] == frame]
    hit = [(float((q[4] - q[2]) * (q[5] - q[3])), int(q[1])) for q in r if q[2] <= x <= q[4] and q[3] <= y <= q[5]]
    return min(hit)[1] if hit else None


def link_subject(work, tid, max_gap_s=4.0, min_sim=0.55):
    """Follow one person through the video. Their track is extended across breaks (occlusion,
    leaving the frame, a missed detection) by later / earlier tracks that look the same (clothing
    colour) and appear where they could have moved to. Frames where the box no longer looks like
    the person (an id swapped onto someone passing in front) are dropped, not guessed.
    Saves work/subject.json and returns {frame: box}."""
    z = np.load(os.path.join(work, 'tracks.npz')); R, A = z['rows'], z['app']; meta = json.loads(str(z['meta']))
    fps = meta['fps']; tids = np.unique(R[:, 1]).astype(int)
    T = {}
    for t in tids:
        k = R[:, 1] == t; r = R[k]; o = np.argsort(r[:, 0])
        T[int(t)] = dict(r=r[o], app=A[k][o], ref=np.median(A[k], 0))
    ref = T[tid]['ref']; chain = [tid]
    def frames_of(c): return set(np.concatenate([T[t]['r'][:, 0] for t in c]).astype(int))
    for direction in (1, -1):
        while True:
            used = frames_of(chain)
            edge_t = max(chain, key=lambda t: T[t]['r'][-1, 0]) if direction > 0 else min(chain, key=lambda t: T[t]['r'][0, 0])
            er = T[edge_t]['r'][-1] if direction > 0 else T[edge_t]['r'][0]
            best = None
            for t, d in T.items():
                if t in chain or len(d['r']) < 5: continue
                sr = d['r'][0] if direction > 0 else d['r'][-1]
                gap = (sr[0] - er[0]) * direction
                if not (0 < gap <= max_gap_s * fps): continue
                if len(used & set(d['r'][:, 0].astype(int))) > 2: continue  # seen together: someone else
                sim = _sim(d['ref'], ref)
                h = max(er[5] - er[3], 1); dist = np.hypot((sr[2] + sr[4] - er[2] - er[4]) / 2, (sr[3] + sr[5] - er[3] - er[5]) / 2) / h
                if sim < min_sim or dist > 0.6 + gap / fps * 0.8: continue
                score = sim - 0.15 * dist
                if best is None or score > best[0]: best = (score, t)
            if best is None: break
            chain.append(best[1])
    boxes = {}
    for t in chain:
        r, a = T[t]['r'], T[t]['app']
        for row, ap in zip(r, a):
            if _sim(ap, ref) < 0.35: continue  # does not look like the subject in this frame
            boxes[int(row[0])] = [float(v) for v in row[2:6]]
    json.dump(dict(track=int(tid), chain=[int(c) for c in chain], frames=len(boxes)), open(os.path.join(work, 'subject.json'), 'w'))
    np.save(os.path.join(work, 'subject_boxes.npy'), np.array([[f, *b] for f, b in sorted(boxes.items())], np.float32).reshape(-1, 5))
    return boxes


def load(work):
    """Everything known about the chosen subject, per video frame."""
    z = np.load(os.path.join(work, 'tracks.npz')); meta = json.loads(str(z['meta']))
    n = meta['N']; frames = np.arange(n)
    boxes = np.full((n, 4), np.nan, np.float32)
    sb = np.load(os.path.join(work, 'subject_boxes.npy'))
    for row in sb: boxes[int(row[0])] = row[1:]
    R = z['rows']; others = {}
    sel = set(json.load(open(os.path.join(work, 'subject.json')))['chain'])
    for row in R:
        if int(row[1]) not in sel or not np.isfinite(boxes[int(row[0])]).all():
            others.setdefault(int(row[0]), []).append(row[2:6])
    D = dict(frames=frames, shot=_shots(z['thumbs']), boxes=boxes, meta=meta, others=others,
             kps=np.full((n, 33, 3), np.nan, np.float32), wb=None, ext=None, sam={})
    A, D['wb'], D['ext'] = _rtmw_mp(work)
    if A is not None:
        D['kps'] = temporal_check(A, D['shot'], np.isfinite(A[..., 0]).any(1))
    D['kps_s'] = smooth_kps(D['kps'], D['shot'])
    sp = os.path.join(work, f'masks_v{MASK_VER}.npz')
    if os.path.exists(sp):
        m = np.load(sp); W = meta['W']
        for k, idx in enumerate(m['index']):
            D['sam'][int(idx)] = np.unpackbits(m['masks'][k], axis=-1)[:, :W].astype(bool)
    D['depth'] = {}
    dp = os.path.join(work, f'depth_v{DEPTH_VER}.npz')
    if os.path.exists(dp):
        z = np.load(dp)
        for k, idx in enumerate(z['index']): D['depth'][int(idx)] = z['depth'][k]
    return D


def merge_shots(shot, thumbs, thr=0.175, tiny=20):
    """A jump in the picture is not always a new camera: time-lapse steps, exposure changes and
    people walking through look like cuts. Consecutive shots whose backgrounds match (exposure-
    normalised, ignoring the 40% of pixels that changed most, i.e. the people) are joined, and a
    shot shorter than `tiny` frames joins its closer neighbour."""
    def nz(x):
        x = cv2.GaussianBlur(x, (0, 0), 1); return (x - x.mean()) / (x.std() + 1e-6)
    def bgdiff(a, b):
        A = nz(np.median(thumbs[shot == a][-8:], axis=0)); B = nz(np.median(thumbs[shot == b][:8], axis=0))
        df = np.sort(np.abs(A - B).ravel()); return float(df[:int(len(df) * 0.6)].mean())
    ids = list(np.unique(shot)); diffs = [bgdiff(a, b) for a, b in zip(ids[:-1], ids[1:])]
    join = [d < thr for d in diffs]
    for k, sid in enumerate(ids):
        if (shot == sid).sum() >= tiny: continue
        left = diffs[k - 1] if k > 0 else 9; right = diffs[k] if k < len(diffs) else 9
        if min(left, right) < 0.3:
            if left <= right: join[k - 1] = True
            else: join[k] = True
    new = shot.copy(); cur = ids[0]
    for k, b in enumerate(ids[1:]):
        if not join[k]: cur = b
        new[shot == b] = cur
    _, new = np.unique(new, return_inverse=True)
    return new


def smooth_kps(kps, shot, sigma=1.6):
    """Zero-phase Gaussian smoothing over time inside each shot, weighted by visibility.
    Short gaps are bridged from their neighbours."""
    out = kps.copy()
    r = int(3 * sigma); g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    for s in np.unique(shot):
        idx = np.where(shot == s)[0]
        P = kps[idx]
        for j in range(33):
            w = np.nan_to_num(P[:, j, 2], nan=0.0) * np.isfinite(P[:, j, 0])
            den = np.convolve(w, g, 'same')
            for c in range(2):
                num = np.convolve(np.nan_to_num(P[:, j, c]) * w, g, 'same')
                out[idx, j, c] = np.where(den > 0.15, num / np.maximum(den, 1e-6), np.nan)
    return out


# ============================================================ geometry =====================
def body_scale(P):
    """Robust body size in px: works for front and side views."""
    sw = np.linalg.norm(P[LSH, :2] - P[RSH, :2])
    tl = np.linalg.norm((P[LSH, :2] + P[RSH, :2]) / 2 - (P[LHP, :2] + P[RHP, :2]) / 2)
    return max(sw, 0.62 * tl, 1.0)


def _capsule(img, a, b, ra, rb, val=255):
    """Filled tapered capsule from a (radius ra) to b (radius rb)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a; L = np.linalg.norm(d)
    cv2.circle(img, _pt(a), int(round(ra)), val, -1, cv2.LINE_AA)
    cv2.circle(img, _pt(b), int(round(rb)), val, -1, cv2.LINE_AA)
    if L < 1e-3: return
    n = np.array([-d[1], d[0]]) / L
    poly = np.array([a + n * ra, b + n * rb, b - n * rb, a - n * ra])
    cv2.fillConvexPoly(img, np.round(poly * 4).astype(np.int32), val, cv2.LINE_AA, shift=2)


def _pt(p): return (int(round(p[0])), int(round(p[1])))


def vis_ok(P, *ids, thr=0.35):
    return all(np.isfinite(P[i, 0]) and P[i, 2] >= thr for i in ids)


def envelope(P, shape, sc, widen=1.0, arms=True, head=True, which=('L', 'R'), legs=False):
    """Pose envelope (uint8 mask) at mask scale sc: torso + neck + head + arms + mitten hands.
    widen > 1 gives a generous envelope used to trim the segmentation mask; widen = 1 is the
    'anatomical' body used for the drawn model."""
    E = np.zeros(shape, np.uint8)
    Q = P[:, :2] * sc; S = body_scale(P) * sc
    shm = (Q[LSH] + Q[RSH]) / 2; hpm = (Q[LHP] + Q[RHP]) / 2
    spine = shm - hpm; TL = np.linalg.norm(spine) + 1e-6; u = spine / TL; n = np.array([-u[1], u[0]])
    # torso: convex hull of shoulders/hips pushed out perpendicular to the spine
    chest = max(np.abs(np.dot(Q[LSH] - Q[RSH], n)) / 2, 0.30 * S) + 0.05 * S
    waist = max(np.abs(np.dot(Q[LHP] - Q[RHP], n)) / 2, 0.26 * S) + 0.03 * S
    pts = [Q[LSH], Q[RSH], Q[LHP], Q[RHP],
           shm + n * chest * widen, shm - n * chest * widen,
           shm - u * 0.12 * S + n * chest * widen, shm - u * 0.12 * S - n * chest * widen,
           hpm + n * waist * widen, hpm - n * waist * widen,
           (shm + hpm) / 2 + n * 0.92 * chest * widen, (shm + hpm) / 2 - n * 0.92 * chest * widen]
    hull = cv2.convexHull(np.round(np.array(pts) * 4).astype(np.int32))
    cv2.fillConvexPoly(E, hull, 255, cv2.LINE_AA, shift=2)
    if head and vis_ok(P, NOSE, thr=0.2):
        ears = [Q[i] for i in (LEAR, REAR) if vis_ok(P, i, thr=0.1)]
        hc = (Q[NOSE] + (np.mean(ears, 0) if ears else Q[NOSE])) / 2
        hr = 0.30 * S * widen
        _capsule(E, shm + u * 0.05 * S, hc, 0.20 * S * widen, hr)  # neck into head
        cv2.circle(E, _pt(hc - u * 0.02 * S), int(hr * 1.08), 255, -1, cv2.LINE_AA)
    if arms:
        for side in which:
            sh, el, wr, pi, ix = (LSH, LEL, LWR, LPI, LIN) if side == 'L' else (RSH, REL, RWR, RPI, RIN)
            if not vis_ok(P, el): continue
            _capsule(E, Q[sh], Q[el], 0.17 * S * widen, 0.12 * S * widen)
            if vis_ok(P, wr):
                _capsule(E, Q[el], Q[wr], 0.12 * S * widen, 0.085 * S * widen)
                hand_end = (Q[pi] + Q[ix]) / 2 if vis_ok(P, pi, ix, thr=0.2) else Q[wr] + (Q[wr] - Q[el]) * 0.35
                hw = max(np.linalg.norm(Q[pi] - Q[ix]) / 2 if vis_ok(P, pi, ix, thr=0.2) else 0, 0.07 * S)
                _capsule(E, Q[wr], hand_end + (hand_end - Q[wr]) * 0.25, 0.085 * S * widen, hw * 1.05 * widen)
    if legs:
        for hp, kn, an in ((LHP, 25, 27), (RHP, 26, 28)):
            if not vis_ok(P, kn, thr=0.2): continue
            _capsule(E, Q[hp], Q[kn], 0.24 * S * widen, 0.15 * S * widen)
            if vis_ok(P, an, thr=0.2):
                _capsule(E, Q[kn], Q[an], 0.15 * S * widen, 0.10 * S * widen)
                cv2.circle(E, _pt(Q[an]), int(0.18 * S * widen), 255, -1, cv2.LINE_AA)  # foot
    return E


def trim_region(P, shape, sc):
    """Where the upper body can be: a band along the spine from just below the hips to above
    the head (generous across, so loose tops and the back are kept), plus the arms and hands.
    Everything else in the segmentation (legs, lap, chair, desk, flared hems) is cut away."""
    R = envelope(P, shape, sc, 1.35)
    Q = P[:, :2] * sc; S = body_scale(P) * sc
    shm = (Q[LSH] + Q[RSH]) / 2; hpm = (Q[LHP] + Q[RHP]) / 2
    u = (shm - hpm) / (np.linalg.norm(shm - hpm) + 1e-6); n = np.array([-u[1], u[0]])
    half = max(abs(np.dot(Q[LSH] - Q[RSH], n)) / 2 + 0.45 * S, 1.0 * S)
    bot = hpm - u * 0.04 * S; top = shm + u * 1.5 * S
    poly = np.array([bot + n * half * 0.95, top + n * half, top - n * half, bot - n * half * 0.95])
    cv2.fillConvexPoly(R, np.round(poly * 4).astype(np.int32), 255, cv2.LINE_AA, shift=2)
    return R


def clean(mask, S_px):
    """Largest component, holes filled, edge smoothed in proportion to body size."""
    m = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1: return m * 0
    m = (lab == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = np.zeros_like(m); cv2.drawContours(m, cs, -1, 1, -1)
    k = max(3, int(S_px * 0.06) | 1)
    m = cv2.GaussianBlur(m.astype(np.float32), (k, k), 0) > 0.5
    return m.astype(np.uint8)


def contour_of(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return None
    return max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float32)


def resample(c, step, closed=True):
    if closed: c = np.vstack([c, c[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    if d[-1] < step * 3: return c
    t = np.arange(0, d[-1], step)
    return np.c_[np.interp(t, d, c[:, 0]), np.interp(t, d, c[:, 1])]


def smooth_closed(c, sigma):
    r = int(3 * sigma) + 1; g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); g /= g.sum()
    pad = np.vstack([c[-r:], c, c[:r]])
    return np.c_[np.convolve(pad[:, 0], g, 'valid'), np.convolve(pad[:, 1], g, 'valid')]


def open_runs(points, keep):
    """Split a closed point loop into open runs where keep is True."""
    if keep.all(): return [np.vstack([points, points[:1]])]
    if not keep.any(): return []
    start = int(np.argmin(keep))  # a dropped point: rotate so runs don't wrap
    pts = np.roll(points, -start, axis=0); kp = np.roll(keep, -start)
    runs, cur = [], []
    for p, k in zip(pts, kp):
        if k: cur.append(p)
        elif cur: runs.append(np.array(cur)); cur = []
    if cur: runs.append(np.array(cur))
    return runs


def candidates(D, every=20, extra=()):
    """Analysed-frame indices that can be sketched: every N source frames from each shot's start."""
    out = set(); fr = D['frames']
    for s_ in np.unique(D['shot']):
        idx = np.where(D['shot'] == s_)[0]
        out |= {int(i) for i in idx if (fr[i] - fr[idx[0]]) % every == 0}
    fl = list(fr)
    out |= {fl.index(f) for f in extra if f in fl}
    return sorted(i for i in out if np.isfinite(D['boxes'][i]).all())


def _read_frames(video, frame_numbers):
    """Yield (frame_number, bgr) in order, reading straight through runs of neighbouring frames."""
    cap = cv2.VideoCapture(video); pos = -1
    for f in sorted(set(int(x) for x in frame_numbers)):
        if f != pos + 1 or pos < 0:
            if 0 < f - pos <= 8 and pos >= 0:
                for _ in range(f - pos - 1): cap.grab()
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read(); pos = f
        if ok: yield f, img


COCO2MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


# ============================================================ RTMW whole-body pose ==========
# RTMW-x (OpenMMLab, Apache 2.0): 133 points = 17 body + 6 feet + 68 face + 2 x 21 hand.
# Hand-to-MediaPipe slots: pinky / index / thumb knuckles; feet: heel and big toe.
WB_TO_MP = {**{c: m for c, m in zip(range(17), COCO2MP)},
            91 + 17: LPI, 91 + 5: LIN, 91 + 2: LTH, 112 + 17: RPI, 112 + 5: RIN, 112 + 2: RTH,
            19: 29, 17: 31, 22: 30, 20: 32}


def _wb_vis(score):
    return np.clip((score - 1.0) / 3.0, 0, 1)  # RTMW SimCC score (about 0..8) -> 0..1


def _rtmw_mp(work):
    p = os.path.join(work, 'pose.npz')
    if not os.path.exists(p): return None, None, None
    z = np.load(p); wb = z['kps']; n = len(wb)
    A = np.full((n, 33, 3), np.nan, np.float32)
    ok = z['done'] & np.isfinite(wb[:, 0, 0])
    for c, m in WB_TO_MP.items():
        A[ok, m, :2] = wb[ok, c, :2]; A[ok, m, 2] = _wb_vis(wb[ok, c, 2])
    return A, wb, z['ext']


def temporal_check(K, shot, have, max_jump=0.35):
    """A joint that jumps away from where its neighbours (2 frames each side, same shot) put it,
    and is less sure of itself than they are, is replaced by their interpolation. Catches a wrist
    that snaps onto a nearby object for one frame."""
    K = K.copy(); n = len(K)
    for i in np.where(have)[0]:
        P = K[i]
        if not np.isfinite(P[[LSH, RSH, LHP, RHP], 0]).all(): continue
        S = body_scale(P)
        nb = [j for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n and shot[j] == shot[i] and have[j]]
        if len(nb) < 2: continue
        Q = K[nb]
        for j in range(33):
            q = Q[:, j]; q = q[np.isfinite(q[:, 0]) & (q[:, 2] > 0.4)]
            if len(q) < 2 or not np.isfinite(P[j, 0]): continue
            med = np.median(q[:, :2], 0)
            if np.linalg.norm(P[j, :2] - med) > max_jump * S and P[j, 2] < np.median(q[:, 2]):
                K[i, j, :2] = med; K[i, j, 2] = float(np.median(q[:, 2])) * 0.8
    return K


def pose_rtmw(work, video, D, todo, progress=None):
    """Whole-body joints on frames `todo`. The crop starts at the person box; if confident joints
    reach its edge (an arm stretched out), it is grown to include them and the pose is re-run."""
    if not os.path.exists(RTMW_W): return False
    from rtmlib import RTMPose
    p = os.path.join(work, 'pose.npz'); n = len(D['frames'])
    if os.path.exists(p):
        z = np.load(p); wb, done, ext = z['kps'], z['done'], z['ext']
    else:
        wb = np.full((n, 133, 3), np.nan, np.float32); done = np.zeros(n, bool); ext = np.full((n, 4), np.nan, np.float32)
    todo = [i for i in todo if not done[i] and np.isfinite(D['boxes'][i]).all()]
    if todo:
        net = _fast_session(RTMPose(RTMW_W, model_input_size=(288, 384), backend='onnxruntime', device=device()), RTMW_W)
        idx_of = {int(D['frames'][i]): i for i in todo}
        try:
            _pose_frames(video, D, net, idx_of, wb, done, ext, todo, progress)
        finally:  # keep finished frames, also when the job is stopped part-way
            np.savez_compressed(p, kps=wb, done=done, ext=ext)
    done[[i for i in range(n) if not np.isfinite(D['boxes'][i]).all()]] = True
    np.savez_compressed(p, kps=wb, done=done, ext=ext)
    return True


def _pose_frames(video, D, net, idx_of, wb, done, ext, todo, progress):
        t0 = time.time()
        for k, (f, img) in enumerate(_read_frames(video, idx_of)):
            i = idx_of[f]; Hh, Ww = img.shape[:2]
            b = D['boxes'][i].astype(np.float64)
            for _ in range(3):
                kk, ss = net(img, [b.tolist()]); kk, ss = kk[0], ss[0]
                good = (ss > 2.5) & (np.arange(133) < 23) | (ss > 3.0) & (np.arange(133) >= 91)
                if good.sum() < 4: break
                pts = kk[good]; w, h = b[2] - b[0], b[3] - b[1]
                kb = np.r_[pts.min(0), pts.max(0)]
                near = (kb[0] < b[0] + 0.06 * w) | (kb[1] < b[1] + 0.06 * h) | (kb[2] > b[2] - 0.06 * w) | (kb[3] > b[3] - 0.06 * h)
                if not near: break
                m = 0.12 * max(w, h)
                nb = np.clip(np.r_[np.minimum(b[:2], kb[:2] - m), np.maximum(b[2:], kb[2:] + m)], 0, [Ww, Hh, Ww, Hh])
                if np.allclose(nb, b, atol=4): break
                b = nb
            wb[i, :, :2] = kk; wb[i, :, 2] = ss; done[i] = True
            good = ((ss > 2.5) & (np.arange(133) < 23)) | ((ss > 3.0) & (np.arange(133) >= 91))
            ext[i] = np.r_[np.minimum(D['boxes'][i][:2], kk[good].min(0)), np.maximum(D['boxes'][i][2:], kk[good].max(0))] if good.any() else D['boxes'][i]
            if k % 50 == 0: print(f'  pose {k + 1}/{len(todo)}  ({(time.time() - t0) / (k + 1):.2f} s/frame)', flush=True)
            if progress and k % 10 == 0: progress(k / len(todo), f'body and hand joints {k}/{len(todo)}')


# ============================================================ precise masks (SAM 2) ========
ARM_BONES = [(LSH, LEL), (LEL, LWR), (RSH, REL), (REL, RWR)]
LEG_BONES = [(LHP, 25), (25, 27), (RHP, 26), (26, 28)]


def _along(P, a, b, n=4):
    return [P[a, :2] + (P[b, :2] - P[a, :2]) * t for t in np.linspace(0.15, 0.85, n)]


_SAM = {}


def _sam2():
    if 'p' not in _SAM:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        _SAM['p'] = SAM2ImagePredictor(build_sam2(SAM2_CFG, SAM2_W, device=device()))
        if device() == 'cpu':
            import torch; torch.set_num_threads(int(os.environ.get('FS_THREADS', 0)) or os.cpu_count() or 4)
    return _SAM['p']


def _leg_seen(img, P, hip, knee):
    """Is the thigh from `hip` to `knee` actually visible? Its far end should look like its near
    end (same trousers or skin). A knee guessed behind a basket of vegetables does not."""
    S = body_scale(P); r = max(3, int(0.05 * S)); Hh, Ww = img.shape[:2]
    def patch(t):
        x, y = (P[hip, :2] + (P[knee, :2] - P[hip, :2]) * t).astype(int)
        if not (0 <= x < Ww and 0 <= y < Hh): return None
        q = img[max(0, y - r):y + r, max(0, x - r):x + r]
        return cv2.cvtColor(q, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32) if q.size else None
    a, b = patch(0.25), patch(0.85)
    if a is None or b is None: return False
    d = np.linalg.norm(np.median(a, 0) - np.median(b, 0))
    return bool(d < 28)


class _Crop:
    """SAM on a close-up of the subject instead of the whole frame. SAM shrinks its input to 1024 px,
    so in a wide 1080p shot a person gets 2-3x more pixels this way and the edges are much sharper.
    Prompts are given and masks returned in full-frame coordinates, as with the plain predictor."""
    def __init__(self, pred, img_rgb, box, margin=0.3):
        Hh, Ww = img_rgb.shape[:2]; w, h = box[2] - box[0], box[3] - box[1]; m = margin * max(w, h)
        self.x0, self.y0 = int(max(0, box[0] - m)), int(max(0, box[1] - m))
        self.x1, self.y1 = int(min(Ww, box[2] + m)), int(min(Hh, box[3] + m)); self.shape = (Hh, Ww)
        self.pred = pred; pred.set_image(np.ascontiguousarray(img_rgb[self.y0:self.y1, self.x0:self.x1]))

    def predict(self, box=None, point_coords=None, point_labels=None, multimask_output=False):
        o = np.array([self.x0, self.y0], np.float32)
        kw = dict(multimask_output=multimask_output)
        if box is not None:
            b = np.array(box, np.float32).copy(); b[:2] -= o; b[2:] -= o
            kw['box'] = np.clip(b, 0, [self.x1 - self.x0 - 1, self.y1 - self.y0 - 1] * 2)
        if point_coords is not None: kw.update(point_coords=np.array(point_coords, np.float32) - o, point_labels=point_labels)
        ms, sc, lg = self.pred.predict(**kw)
        full = np.zeros((len(ms), *self.shape), ms.dtype); full[:, self.y0:self.y1, self.x0:self.x1] = ms
        return full, sc, lg


def _sam_one(pred, box, pts, neg=()):
    pts = [list(map(float, q)) for q in pts]; neg = [list(map(float, q)) for q in neg]
    kw = {}
    if pts or neg:
        kw = dict(point_coords=np.array(pts + neg, np.float32), point_labels=np.array([1] * len(pts) + [0] * len(neg), np.int32))
    m, sc, _ = pred.predict(box=np.array(box, np.float32), multimask_output=False, **kw)
    return m[0] > 0.5


def _best_mask(pred, P, boxes, pts, neg, shape):
    """SAM's three alternatives for each box; keep the one that best matches where the skeleton
    says the body is and has the fewest speckle holes (patterned cloth breaks masks up)."""
    Hh, Ww = shape
    have_pose = np.isfinite(P[[LSH, RSH, LHP, RHP], 0]).all()
    env = (envelope(P, (Hh, Ww), 1.0, 1.3, legs=True) > 0) if have_pose else None
    kw = {}
    allp = [list(map(float, q)) for q in pts] + [list(map(float, q)) for q in neg]
    if allp: kw = dict(point_coords=np.array(allp, np.float32), point_labels=np.array([1] * len(pts) + [0] * len(neg), np.int32))
    best, bs = None, -9
    S = body_scale(P) if have_pose else 0.3 * (boxes[0][3] - boxes[0][1])
    k = max(3, int(0.04 * S) | 1); el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    for box in boxes:
        ms, sc, _ = pred.predict(box=np.array(box, np.float32), multimask_output=True, **kw)
        for m, q in zip(ms, sc):
            m = m > 0.5; a = m.sum()
            if a < 100: continue
            holes = (cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, el) > 0).sum() - a
            fit = ((m & env).sum() / max((m | env).sum(), 1)) if env is not None else 0.5
            score = fit - 1.5 * holes / a + 0.3 * float(q)
            if score > bs: best, bs = m, score
    return best if best is not None else np.zeros((Hh, Ww), bool)


def refine(work, video, D, todo, progress=None):
    """Precise masks of the subject with SAM 2.1 on frames `todo` (skips frames already done).
    Prompt: a box around every confident joint (so a stretched arm is inside it), the joints as
    points, and the centres of other people overlapping the subject as 'not this' points. Then
    each arm and hand is checked: if the mask does not cover the bone, SAM is asked for that
    limb alone and the limb-shaped part is added."""
    sp = os.path.join(work, f'masks_v{MASK_VER}.npz')
    have = {}
    if os.path.exists(sp):
        z = np.load(sp); have = {int(i): z['masks'][k] for k, i in enumerate(z['index'])}
    todo = [i for i in todo if i not in have and np.isfinite(D['boxes'][i]).all()]
    if not todo: return
    pred = _sam2()
    idx_of = {int(D['frames'][i]): i for i in todo}; t0 = time.time()
    ctx = _sam_ctx(); ctx.__enter__()
    try:
        _refine_frames(work, video, D, todo, progress, pred, idx_of, t0, have, sp)
    finally:  # keep finished frames, also when the job is stopped part-way
        ctx.__exit__(None, None, None)
        if have:
            keys = sorted(have)
            np.savez_compressed(sp, index=np.array(keys), masks=np.array([have[k] for k in keys]))


def _refine_frames(work, video, D, todo, progress, pred0, idx_of, t0, have, sp):
    # positive points: head, arms, hands, hips, and a knee only if it is really seen (see _leg_seen):
    # with the legs hidden behind goods the pose model still guesses knees, confidently, and SAM
    # would then take the goods for legs
    PTS = [NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHP, RHP, LIN, RIN]
    for k, (f, img) in enumerate(_read_frames(video, idx_of)):
        i = idx_of[f]; P = D['kps_s'][i]; Hh, Ww = img.shape[:2]
        ok = lambda j: np.isfinite(P[j, 0]) and P[j, 2] > 0.5
        pts = [P[j, :2] for j in PTS if ok(j)]  # joints only: SAM degrades with many points
        if np.isfinite(P[[LSH, RSH], 0]).all():
            pts += [P[kn, :2] for hp, kn in ((LHP, 25), (RHP, 26)) if ok(hp) and ok(kn) and _leg_seen(img, P, hp, kn)]
        box = D['boxes'][i].astype(np.float64)
        if D.get('ext') is not None and np.isfinite(D['ext'][i]).all(): box = D['ext'][i].astype(np.float64)
        if pts:
            q = np.array(pts); w, h = box[2] - box[0], box[3] - box[1]
            box = np.r_[np.minimum(box[:2], q.min(0) - 0.04 * max(w, h)), np.maximum(box[2:], q.max(0) + 0.04 * max(w, h))]
        box = np.clip(box, 0, [Ww - 1, Hh - 1, Ww - 1, Hh - 1])
        w_, h_ = box[2] - box[0], box[3] - box[1]
        loose = np.clip(box + [-0.08 * w_, -0.05 * h_, 0.08 * w_, 0.05 * h_], 0, [Ww - 1, Hh - 1, Ww - 1, Hh - 1])
        pred = _Crop(pred0, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), loose) if CROP_SAM else pred0
        if not CROP_SAM: pred.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        m = _best_mask(pred, P, [box, loose], pts, [], (Hh, Ww))
        # only if the mask swallowed part of someone else, ask again with a 'not this' point on them
        neg = []
        for ob in D['others'].get(i, []):
            if _inside(ob, D['boxes'][i]) > 0.85: continue  # most likely a part of the subject itself
            x0, y0, x1, y1 = np.clip(np.array(ob, int), 0, [Ww - 1, Hh - 1, Ww - 1, Hh - 1])
            core = m[y0 + (y1 - y0) // 5:y1 - (y1 - y0) // 3, x0 + (x1 - x0) // 4:x1 - (x1 - x0) // 4]
            if core.size and core.mean() > 0.3:
                c = np.array([(ob[0] + ob[2]) / 2, ob[1] + 0.4 * (ob[3] - ob[1])])
                if not pts or min(np.linalg.norm(np.array(pts) - c, axis=1)) > 0.08 * (box[3] - box[1]): neg.append(c)
        if neg: m = _best_mask(pred, P, [box, loose], pts, neg, (Hh, Ww))
        if np.isfinite(P[[LSH, RSH], 0]).all():
            S = body_scale(P)
            # part completion: every body part that is visible but not covered by the mask is asked
            # for on its own, and only the part-shaped piece is added (never the surroundings)
            parts = []  # (a, b, radius as a share of S)
            for chain in ((LSH, LEL, LWR, LIN), (RSH, REL, RWR, RIN)):
                parts += [(a_, b_, 0.16 if b_ in (LIN, RIN) else 0.13) for a_, b_ in zip(chain[:-1], chain[1:])]
            for hp, kn, an in ((LHP, 25, 27), (RHP, 26, 28)):
                if ok(hp) and ok(kn) and _leg_seen(img, P, hp, kn):
                    parts.append((hp, kn, 0.2))
                    if ok(an) and P[an, 2] > 0.6 and _leg_seen(img, P, kn, an): parts.append((kn, an, 0.14))
            for a_, b_, rr in parts:
                if not (ok(a_) and ok(b_)): continue
                samp = np.array(_along(P, a_, b_, 6)).astype(int)
                samp = samp[(samp[:, 0] >= 0) & (samp[:, 1] >= 0) & (samp[:, 0] < Ww) & (samp[:, 1] < Hh)]
                if len(samp) == 0 or m[samp[:, 1], samp[:, 0]].mean() >= 0.8: continue
                lp = [P[a_, :2], P[b_, :2]] + _along(P, a_, b_, 3)
                q = np.array(lp); r = 0.35 * S
                lb = np.clip(np.r_[q.min(0) - r, q.max(0) + r], 0, [Ww - 1, Hh - 1, Ww - 1, Hh - 1])
                lm = _sam_one(pred, lb, lp)
                corridor = np.zeros((Hh, Ww), np.uint8)
                _capsule(corridor, P[a_, :2], P[b_, :2], rr * S * 1.3, rr * S, 1)
                m |= lm & (corridor > 0)
            # torso: the quad between shoulders and hips
            if all(ok(j) for j in (LSH, RSH, LHP, RHP)):
                quad = np.array([P[LSH, :2], P[RSH, :2], P[RHP, :2], P[LHP, :2]], np.float32)
                c = quad.mean(0); inner = (c + (quad - c) * 0.7).astype(np.int32)
                tq = np.zeros((Hh, Ww), np.uint8); cv2.fillConvexPoly(tq, inner, 1)
                if tq.sum() and m[tq > 0].mean() < 0.8:
                    tp = [c] + list(c + (quad - c) * 0.45)
                    q = quad; lb = np.clip(np.r_[q.min(0) - 0.1 * S, q.max(0) + 0.1 * S], 0, [Ww - 1, Hh - 1, Ww - 1, Hh - 1])
                    lm = _sam_one(pred, lb, tp)
                    outer = np.zeros((Hh, Ww), np.uint8); cv2.fillConvexPoly(outer, (c + (quad - c) * 1.15).astype(np.int32), 1)
                    m |= lm & (outer > 0)
        have[i] = np.packbits(m, axis=-1)
        if k % 10 == 0: print(f'  outline {k + 1}/{len(todo)}  ({(time.time() - t0) / (k + 1):.1f} s/frame)', flush=True)
        if progress: progress((k + 1) / len(todo), f'exact outlines {k + 1}/{len(todo)}')


def body_mask(D, i, full=True, holes=False):
    """The person's mask at full resolution with occlusions removed (SAM 2):
    pieces that are not on the body dropped, and gaps left by thin
    things in front of the body (chair legs, a desk edge, a bucket rim) bridged, but only
    inside where the skeleton says a limb or the torso is, so real gaps (arm akimbo) stay."""
    meta = D['meta']; W, H = meta['W'], meta['H']
    P = D['kps_s'][i]
    m = D['sam'].get(i)
    if m is None: return np.zeros((H, W), np.uint8), None  # no exact mask: draw nothing, never guess
    m = m.astype(np.uint8)
    if not np.isfinite(P[[LSH, RSH, LHP, RHP], 0]).all():
        return clean(m, max(30, math.sqrt(m.sum()) * 0.35)), None
    S = body_scale(P)
    env = envelope(P, (H, W), 1.0, 1.25, legs=full)
    # keep only pieces of the mask that sit on the body
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    for c in range(1, n):
        piece = lab == c
        if (env[piece] > 0).mean() > 0.35 and st[c, cv2.CC_STAT_AREA] > (0.08 * S) ** 2: keep[c] = True
    m = keep[lab].astype(np.uint8)
    # bridge occluders: closing, accepted only inside the body envelope
    inside = (envelope(P, (H, W), 1.0, 1.5, legs=full) > 0).astype(np.uint8)
    # a gap is an occluder only if a bone runs through it (a chair leg across a thigh); a gap
    # between two body parts (arm and torso) has no bone in it and stays open
    bones = np.zeros((H, W), np.uint8); t = max(3, int(0.05 * S))
    mid_sh = (P[LSH] + P[RSH]) / 2
    legs_seen = {h: np.isfinite(P[[k_, a_], 0]).all() and P[a_, 2] > 0.7 for h, k_, a_ in ((LHP, 25, 27), (RHP, 26, 28))}
    for a, b in ((LSH, LEL), (LEL, LWR), (RSH, REL), (REL, RWR), (LHP, 25), (25, 27), (RHP, 26), (26, 28),
                 (LSH, LHP), (RSH, RHP), (LSH, RSH), (LHP, RHP)):
        if (a, b) in ((LHP, 25), (25, 27)) and not legs_seen[LHP]: continue  # leg guessed behind something
        if (a, b) in ((RHP, 26), (26, 28)) and not legs_seen[RHP]: continue
        if np.isfinite(P[[a, b], 0]).all() and min(P[a, 2], P[b, 2]) > 0.3:
            cv2.line(bones, _pt(P[a]), _pt(P[b]), 1, t)
    if np.isfinite(P[NOSE, 0]): cv2.line(bones, _pt(P[NOSE]), _pt(mid_sh), 1, t)
    for frac in (0.14, 0.32):  # thin occluders first, then thicker ones (desk legs, a stool seat)
        k = max(5, int(frac * S) | 1)
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        add = (closed & inside & (1 - m)).astype(np.uint8)
        n3, lab3, st3, _ = cv2.connectedComponentsWithStats(add, 8)
        if n3 > 1:
            on_bone = np.zeros(n3, bool); on_bone[np.unique(lab3[(bones > 0) & (add > 0)])] = True
            ok = on_bone | (st3[:, cv2.CC_STAT_AREA] < (0.04 * S) ** 2); ok[0] = False
            m = m | ok[lab3].astype(np.uint8)
    # drop detail thinner than a forearm (fingers, a held cloth, toes) and fill nicks of that size
    k2 = max(3, int(0.08 * S) | 1); el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, el)  # no closing here: it would shut narrow arm-torso gaps
    # largest piece, holes filled, edge lightly smoothed (precise: ~1% of body size)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1: return m, S
    m = (lab == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m); cv2.drawContours(filled, cs, -1, 1, -1)
    if holes:  # keep real gaps (arm akimbo, between the legs) open; fill only specks inside the body
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats((filled & (1 - m)).astype(np.uint8), 4)
        small = np.r_[False, st2[1:, cv2.CC_STAT_AREA] < (0.06 * S) ** 2]
        # slits: a seam between crossed limbs or a fold, never wider than ~2.5% of body size
        if n2 > 1:
            dist = cv2.distanceTransform((lab2 > 0).astype(np.uint8), cv2.DIST_L2, 3)
            widest = np.zeros(n2, np.float32); np.maximum.at(widest, lab2.ravel(), dist.ravel())
            small |= np.r_[False, widest[1:] < 0.0125 * S]
        m = (m | small[lab2]).astype(np.uint8)
    else:
        m = filled
    g = max(3, int(S * 0.025) | 1)
    m = (cv2.GaussianBlur(m.astype(np.float32), (g, g), 0) > 0.5).astype(np.uint8)
    return m, S


def _on_border(c, W, H, S):
    d = max(3.0, 0.02 * S)
    return (c[:, 0] < d) | (c[:, 1] < d) | (c[:, 0] > W - 1 - d) | (c[:, 1] > H - 1 - d)


def outline(D, i, upper=False):
    """One clean outer line around the body (full figure, or the upper body left open at the
    hips). Returns (lines in mask coordinates, filled body at mask scale)."""
    meta = D['meta']; sc = meta['SW'] / meta['W']; W, H = meta['W'], meta['H']
    m, S = body_mask(D, i, full=True)  # whole body first; the upper-body cut comes after
    c = contour_of(m)
    if c is None: return [], None
    S = S or math.sqrt(m.sum()) * 0.35
    step = max(2.0, S * 0.012)
    c = smooth_closed(resample(c, step), max(1.0, S * 0.02 / step))
    small = cv2.resize(m, (meta['SW'], meta['SH']), interpolation=cv2.INTER_AREA) > 0
    if not upper:
        edge = _on_border(c, W, H, S)
        if edge.any():  # the body leaves the frame: leave the line open there
            runs = [r for r in open_runs(c, ~edge) if len(r) > 3]
            return [r * sc for r in runs], small
        return [np.vstack([c, c[:1]]) * sc], small
    P = D['kps_s'][i]; Pf = P.copy()
    reg = trim_region(Pf, (H, W), 1.0)
    body = (m & (reg > 0)).astype(np.uint8)
    cu = contour_of(body)
    if cu is None: return [], small
    cu = smooth_closed(resample(cu, step), max(1.0, S * 0.012 / step))
    cut = cv2.dilate((m & (reg == 0)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=max(1, int(S * 0.02)))
    ci = np.clip(np.round(cu).astype(int), 0, [W - 1, H - 1])
    runs = [r * sc for r in open_runs(cu, cut[ci[:, 1], ci[:, 0]] == 0)]
    runs = [r for r in runs if np.linalg.norm(np.diff(r, axis=0), axis=1).sum() > 0.2 * S * sc]
    return runs, small


# ============================================================ per-frame figure ==============
def figure(D, i, upper=False):
    """(cloud mask, outline polylines, area, small mask) for analysed frame i, in mask coords.
    The cloud is the whole figure with enclosed gaps (hand on the waist) filled in."""
    meta = D['meta']; sc = meta['SW'] / meta['W']
    lines, full = outline(D, i, upper)
    if not lines or full is None: return None
    P = D['kps_s'][i]
    S = body_scale(P) * sc if np.isfinite(P[LSH, 0]) else math.sqrt(full.sum()) * 0.35
    k = max(3, int(S * 0.35) | 1)
    cloud = clean(cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), S)
    return cloud, lines, float(full.sum()), _small(full)


# ============================================================ rendering ====================
def stroke_layer(shape, lines, scale, rng, width, passes=2, wobble=1.2):
    """Charcoal-like strokes: pressure varies along the line, ends taper, 2 slightly offset passes.
    Drawn at 2x and box-filtered down for smooth variable width. Returns coverage 0..1."""
    H, W = shape; SS = 2
    big = np.zeros((H * SS, W * SS), np.uint8)
    for ln in lines:
        ln = ln * scale
        if len(ln) < 3: continue
        n = len(ln); t = np.linspace(0, 1, n)
        for p in range(passes):
            # slow + fine wobble across the line
            nrm = np.gradient(ln, axis=0); nrm = np.c_[-nrm[:, 1], nrm[:, 0]]
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6
            off = _noise(n, rng, 40) * wobble * 1.6 + _noise(n, rng, 6) * wobble * 0.5 + rng.normal(0, wobble * 0.6)
            q = (ln + nrm * off[:, None]) * SS
            pressure = np.clip(0.55 + 0.45 * (0.5 + 0.5 * _noise(n, rng, 60)), 0.35, 1.15)
            taper = np.clip(np.minimum(t, 1 - t) * n / 12, 0.25, 1.0) if not np.allclose(ln[0], ln[-1]) else 1.0
            wv = width * SS * pressure * taper * (1.0 if p == 0 else 0.6)
            val = 255 if p == 0 else 150
            for k in range(n - 1):
                cv2.line(big, (int(q[k, 0] * 4), int(q[k, 1] * 4)), (int(q[k + 1, 0] * 4), int(q[k + 1, 1] * 4)),
                         val, max(1, int(round(wv[k] if np.ndim(wv) else wv))), cv2.LINE_AA, shift=2)
    return cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _noise(n, rng, smooth):
    x = rng.normal(0, 1, n + 2 * smooth)
    g = np.exp(-0.5 * (np.arange(-2 * smooth, 2 * smooth + 1) / max(smooth / 2, 1)) ** 2); g /= g.sum()
    y = np.convolve(x, g, 'same')
    y = y / (y[smooth:-smooth or None].std() if n > 4 * smooth else y.std() + 1e-6)  # unit scale over the whole noise run
    return np.clip(y[smooth:smooth + n], -2.5, 2.5)


def pick_frames(D, figs, change):
    """Per shot, the candidate frames in order; with change > 0 a frame is kept only if its
    silhouette differs from the last kept one by >= change % (max(gained, lost) / previous area)."""
    out = {}
    for s in np.unique(D['shot']):
        idx = [i for i in np.where(D['shot'] == s)[0] if figs.get(i) is not None]
        last = None; sel = []
        for i in idx:
            m = figs[i][3]
            if change > 0 and last is not None:
                gained = (m & ~last).sum(); lost = (~m & last).sum()
                if max(gained, lost) / max(last.sum(), 1) * 100 < change: continue
            sel.append(i); last = m
        if sel: out[int(s)] = sel
    return out


# ============================================================ relative depth ===============
_DEPTH = None


def _depth_net():
    """Depth Anything V2 Small (Apache 2.0): relative depth from a single camera image."""
    global _DEPTH
    if _DEPTH is None:
        import sys, torch
        sys.path.insert(0, os.path.join(HERE, 'third_party'))
        from depth_anything_v2.dpt import DepthAnythingV2
        torch.set_num_threads(os.cpu_count() or 4)
        net = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
        net.load_state_dict(torch.load(DEPTH_W, map_location='cpu')); _DEPTH = net.to(device()).eval()
    return _DEPTH


def depth_frames(work, video, D, todo, progress=None):
    """Relative depth of each drawn frame (near = 1, far = 0), stretched over the whole picture as
    a depth camera view is, stored as 8 bits at half resolution in depth_v<N>.npz."""
    import torch
    have = dict(D.get('depth') or {}); todo = [i for i in todo if i not in have]
    if todo:
        net = _depth_net(); cap = cv2.VideoCapture(video); t0 = time.time()
        W, H = D['meta']['W'], D['meta']['H']
        try:
            for k, i in enumerate(todo):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(D['frames'][i])); ok, img = cap.read()
                if not ok: continue
                if img.shape[1] != W: img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                with torch.no_grad(): d = net.infer_image(img, 518)
                lo, hi = np.percentile(d, (1, 99.5)); d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
                have[i] = cv2.resize((d * 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
                if k % 10 == 0: print(f'  depth {k + 1}/{len(todo)}  ({(time.time() - t0) / (k + 1):.1f} s/frame)', flush=True)
                if progress: progress((k + 1) / len(todo), f'depth {k + 1}/{len(todo)}')
        finally:
            idx = sorted(have)
            if idx: np.savez_compressed(os.path.join(work, f'depth_v{DEPTH_VER}.npz'), index=np.array(idx), depth=np.stack([have[j] for j in idx]))
    D['depth'] = have


def depth_colour(D, i, m):
    """The person's relative depth, coloured like a depth camera view (inferno: near yellow, far
    dark purple), with everything that is not the person removed (black). None without depth."""
    d = (D.get('depth') or {}).get(i)
    if d is None: return None
    H, W = m.shape
    col = cv2.applyColorMap(cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
    col[m == 0] = 0
    return col


def render(D, out_dir, every=20, change=0.0, upper=False, dark=False, opacity=0.7, max_side=1400):
    meta = D['meta']; shape = (meta['SH'], meta['SW']); fps = meta.get('fps', 30) or 30
    os.makedirs(os.path.join(out_dir, 'frames'), exist_ok=True)
    figs = {i: figure(D, i, upper) for i in candidates(D, every)}
    sel = pick_frames(D, figs, change)
    results = dict(every=every, change=change, upper=upper, fps=fps, shots={}); tiles = []
    for s, idxs in sel.items():
        U = np.zeros(shape, np.uint8)
        for i in idxs: U |= figs[i][0]
        ys, xs = np.where(U > 0)
        if len(xs) < 50: continue
        pad = int(0.08 * max(np.ptp(xs), np.ptp(ys))) + 10
        x0, x1 = max(0, xs.min() - pad), min(shape[1], xs.max() + pad)
        y0, y1 = max(0, ys.min() - pad), min(shape[0], ys.max() + pad)
        scale = min(2.0, max_side / max(x1 - x0, y1 - y0)); oh, ow = int((y1 - y0) * scale), int((x1 - x0) * scale)
        rng = np.random.default_rng(7)
        # outlines: every selected frame on one sheet
        ink = np.ones((oh, ow), np.float32)
        width = max(oh, ow) / 520
        per = max(0.12, 1 - (1 - opacity) ** (1 / max(1, len(idxs) ** 0.5))) if len(idxs) > 1 else opacity
        for i in idxs:
            ink *= 1 - per * stroke_layer((oh, ow), [l - [x0, y0] for l in figs[i][1]], scale, rng, width)
        sketch = 1 - ink
        # cloud: each frame's covered area as a translucent layer; darker where covered more often
        lay = np.ones((oh, ow), np.float32); a = max(0.06, 1 - 0.3 ** (1 / len(idxs)))
        for i in idxs:
            m = cv2.resize(figs[i][0][y0:y1, x0:x1].astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR)
            lay *= 1 - a * cv2.GaussianBlur(m, (0, 0), 1.5)
        grain = cv2.GaussianBlur(rng.normal(0, 1, (oh, ow)).astype(np.float32), (0, 0), 1.0)
        cloud = np.clip((1 - lay) * 0.75 * (1 + 0.06 * grain), 0, 1)
        _save(os.path.join(out_dir, f'sketch_shot{s}.png'), sketch, dark)
        _save(os.path.join(out_dir, f'cloud_shot{s}.png'), cloud, dark)
        _save(os.path.join(out_dir, f'both_shot{s}.png'), 1 - (1 - cloud * 0.6) * (1 - sketch), dark)
        for i in idxs:  # per frame: solid silhouette, clean line, area covered, charcoal line
            f = int(D['frames'][i]); base = os.path.join(out_dir, 'frames', f'f{f:05d}_')
            r = draw_crisp(D, i, dark=dark)
            if r:
                for k_, v in r.items(): cv2.imwrite(base + k_ + '.png', v)
            cv2.imwrite(base + 'charcoal.png', draw_single(D, i, figs[i], dark=dark)[0])
        k_ = meta['W'] / meta['SW']  # shot window in full-resolution pixels, square, for the grid
        side = int(max(x1 - x0, y1 - y0) * k_); cx, cy = (x0 + x1) / 2 * k_, (y0 + y1) / 2 * k_
        win = (cx - side / 2, cy - side / 2, side)
        for i in idxs:
            r = draw_crisp(D, i, size=360, dark=dark, line_px=1.6, window=win)
            if r: tiles.append((s, int(D['frames'][i]), r, cv2.imread(os.path.join(out_dir, 'frames', f'f{int(D["frames"][i]):05d}_charcoal.png'), 0)))
        fr = [int(D['frames'][i]) for i in idxs]
        results['shots'][s] = dict(frames=fr, seconds=[round(f / fps, 2) for f in fr],
                                   start=int(D['frames'][np.where(D['shot'] == s)[0][0]]),
                                   end=int(D['frames'][np.where(D['shot'] == s)[0][-1]]))
    if tiles:
        multi = len({t[0] for t in tiles}) > 1
        for style in ('silhouette', 'line', 'cloud', 'charcoal', 'depth', 'pair'):
            cells = [(t[3] if style == 'charcoal' else t[2][style],
                      f'{t[1] / fps:.2f} s  f{t[1]}' + (f'  shot {t[0]}' if multi else ''))
                     for t in tiles if (t[3] is not None if style == 'charcoal' else style in t[2])]
            if cells: _grid(cells, os.path.join(out_dir, f'grid_{style}.png'), dark)
    json.dump(results, open(os.path.join(out_dir, 'selection.json'), 'w'), indent=1)
    return results


def _grid(cells, path, dark, tile=360, cap=30, gap=8):
    """All drawings on one sheet, in time order, each captioned with its time and frame."""
    n = len(cells); colour = any(c[0].ndim == 3 for c in cells)
    tw = int(round(tile * cells[0][0].shape[1] / cells[0][0].shape[0]))  # wide cells (side by side) stay wide
    cols = min(n, max(2 if tw > tile else 4, int(math.ceil(math.sqrt(n * 1.6 * tile / tw)))))
    rows = int(math.ceil(n / cols)); bg, ink = (0, 235) if dark else (255, 60)
    sheet = np.full((rows * (tile + cap + gap) + gap, cols * (tw + gap) + gap) + ((3,) if colour else ()), bg, np.uint8)
    for k, (img, label) in enumerate(cells):
        r, c = divmod(k, cols); x, y = gap + c * (tw + gap), gap + r * (tile + cap + gap)
        if colour and img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        sheet[y:y + tile, x:x + tw] = cv2.resize(img, (tw, tile), interpolation=cv2.INTER_AREA)
        e = (200 if not dark else 70); cv2.rectangle(sheet, (x, y), (x + tw - 1, y + tile - 1), (e,) * 3 if colour else e, 1)
        cv2.putText(sheet, label, (x + 4, y + tile + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (ink,) * 3 if colour else ink, 1, cv2.LINE_AA)
    cv2.imwrite(path, sheet)


def _small(m):
    return cv2.resize(m.astype(np.uint8), (m.shape[1] // 4, m.shape[0] // 4), interpolation=cv2.INTER_AREA) > 0


def _save(path, cov, dark):
    cov = np.clip(cov, 0, 1)
    img = (cov * 255) if dark else (255 - cov * 235)
    cv2.imwrite(path, img.astype(np.uint8))


def draw_single(D, i, fig, size=640, opacity=0.9, dark=False, seed=3):
    """One frame on its own: (outline image, cloud image), each cropped to the person."""
    cloud, lines, _, _ = fig
    allp = np.vstack(lines); ys, xs = np.where(cloud > 0)
    side = max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1])) * 1.24 + 16
    cx, cy = (allp[:, 0].min() + allp[:, 0].max()) / 2, (allp[:, 1].min() + allp[:, 1].max()) / 2
    scale = size / side
    rng = np.random.default_rng(seed)
    cov = stroke_layer((size, size), [l - [cx - side / 2, cy - side / 2] for l in lines], scale, rng, size / 240)
    sk = np.clip(cov * opacity, 0, 1)
    cside = max(np.ptp(xs), np.ptp(ys)) * 1.24 + 16; cs = size / cside
    ccx, ccy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    M = np.float32([[cs, 0, -(ccx - cside / 2) * cs], [0, cs, -(ccy - cside / 2) * cs]])
    cm = cv2.warpAffine(cloud.astype(np.float32), M, (size, size), flags=cv2.INTER_LINEAR)
    cm = cv2.GaussianBlur(cm, (0, 0), max(1.5, size * 0.004))
    grain = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.0)
    cl = np.clip(cm * 0.42 * (1 + 0.08 * grain), 0, 1)
    to_img = (lambda c: (c * 255).astype(np.uint8)) if dark else (lambda c: (255 - c * 235).astype(np.uint8))
    return to_img(sk), to_img(cl)


def draw_crisp(D, i, size=640, dark=False, line_px=None, window=None):
    """Clear, print-like drawings of one frame, all on the same crop:
    'silhouette' solid figure with real gaps (arm akimbo, between legs) kept open,
    'line'       an even, clean outline of that silhouette (outer edge and gap edges),
    'cloud'      the whole area covered, gaps filled, as a solid grey shape."""
    m, S = body_mask(D, i, full=True, holes=True)
    ys, xs = np.where(m > 0)
    if len(xs) < 50 or not S: return None
    k = max(3, int(S * 0.35) | 1)
    cloud = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cs, _ = cv2.findContours(cloud, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cloud = np.zeros_like(m); cv2.drawContours(cloud, cs, -1, 1, -1)
    if window is not None:  # the same window for every frame of a shot (grids): sizes and positions compare
        x0, y0, side = (int(v) for v in window)
    else:
        side = int(max(np.ptp(xs), np.ptp(ys)) * 1.24 + 16)
        cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
        x0, y0 = cx - side // 2, cy - side // 2

    def crop(mask):
        pad = cv2.copyMakeBorder(mask.astype(np.uint8) * 255, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
        return cv2.resize(pad[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    # clean line: contours of the silhouette, smoothed a touch, drawn at 4x and averaged down
    SS = 4; big = np.zeros((size * SS, size * SS), np.uint8); sc = size * SS / side
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    lw = line_px or size / 200
    for c in cs:
        if cv2.contourArea(c) < (0.15 * S) ** 2: continue
        c = c[:, 0, :].astype(np.float32); step = max(2.0, S * 0.01)
        c = smooth_closed(resample(c, step), max(1.0, S * 0.01 / step))
        edge = _on_border(c, m.shape[1], m.shape[0], S)
        for r in (open_runs(c, ~edge) if edge.any() else [np.vstack([c, c[:1]])]):
            if len(r) < 3: continue
            q = ((r - [x0, y0]) * sc * 4).astype(np.int32)
            cv2.polylines(big, [q], False, 255, max(1, int(round(lw * SS))), cv2.LINE_AA, shift=2)
    line = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    out = dict(silhouette=crop(m), line=line, cloud=crop(cloud) * 0.45)
    to_img = (lambda c: (c * 255).astype(np.uint8)) if dark else (lambda c: (255 - c * 255).astype(np.uint8))
    res = {k: to_img(np.clip(v, 0, 1)) for k, v in out.items()}
    col = depth_colour(D, i, m)
    if col is not None:  # the person's depth on black, and the silhouette beside it
        pad = cv2.copyMakeBorder(col, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
        dep = cv2.resize(pad[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side], (size, size), interpolation=cv2.INTER_AREA)
        res['depth'] = dep
        res['pair'] = np.hstack([cv2.cvtColor(res['silhouette'], cv2.COLOR_GRAY2BGR), dep])
    return res


# ============================================================ whole run ====================
def people_sheet(work, video, path, max_people=12):
    """One picture with every person found, numbered by track id, for choosing the subject."""
    P = people(work)[:max_people]; cap = cv2.VideoCapture(video); tiles = []
    for p in P:
        cap.set(cv2.CAP_PROP_POS_FRAMES, p['frame']); ok, img = cap.read()
        if not ok: continue
        x0, y0, x1, y1 = map(int, p['box']); pad = int(0.1 * (y1 - y0))
        c = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        c = cv2.resize(c, (int(240 * c.shape[1] / max(c.shape[0], 1)) or 1, 240))[:, :240]
        t = np.full((280, 240, 3), 255, np.uint8); t[40:280, :c.shape[1]] = c
        cv2.putText(t, f"#{p['id']}  {p['seen']} frames", (6, 28), 0, 0.7, (0, 0, 200), 2); tiles.append(t)
    while len(tiles) % 4: tiles.append(np.full((280, 240, 3), 255, np.uint8))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))
    return P


def run(video, work=None, subject='auto', every=20, change=0.0, upper=False, dark=False, out_dir=None, progress=None):
    """subject: 'auto' (the person seen most and largest), a track id, or 'x,y@frame' (a point on
    the person at that frame)."""
    t0 = time.time(); stem = os.path.splitext(video)[0]
    work = work or stem + '_work'; out_dir = out_dir or stem + '_sketches'
    say = progress or (lambda f, msg: None)
    if not os.path.exists(os.path.join(work, 'tracks.npz')):
        print('1/4 finding and following every person ...', flush=True)
        detect_track(video, work, progress=lambda f, m: say(0.25 * f, m))
    if subject == 'auto':
        tid = people(work)[0]['id']
    elif isinstance(subject, str) and '@' in subject:
        xy, f = subject.split('@'); x, y = map(float, xy.split(','))
        tid = track_at(work, int(f), x, y)
        if tid is None: raise ValueError(f'no person at {x},{y} in frame {f}')
    else:
        tid = int(subject)
    prev = json.load(open(os.path.join(work, 'subject.json'))) if os.path.exists(os.path.join(work, 'subject.json')) else {}
    if prev.get('track') != tid:  # another subject: joints and masks belong to the old one
        for f_ in ('pose.npz', f'masks_v{MASK_VER}.npz'):
            if os.path.exists(os.path.join(work, f_)): os.remove(os.path.join(work, f_))
    link_subject(work, tid)
    D = load(work)
    cand = candidates(D, every)
    near = sorted({j for i in cand for j in range(i - 3, i + 4)
                   if 0 <= j < len(D['frames']) and D['shot'][j] == D['shot'][i] and np.isfinite(D['boxes'][j]).all()})
    print(f'2/4 body and hand joints around {len(cand)} sketch frames (subject #{tid}) ...', flush=True)
    pose_rtmw(work, video, D, near, progress=lambda f, m: say(0.25 + 0.15 * f, m))
    D = load(work)
    print('3/4 exact outlines ...', flush=True)
    refine(work, video, D, cand, progress=lambda f, m: say(0.4 + 0.4 * f, m))
    D = load(work)
    if os.path.exists(DEPTH_W):
        print('   relative depth ...', flush=True)
        depth_frames(work, video, D, cand, progress=lambda f, m: say(0.8 + 0.1 * f, m))
    print('4/4 drawing ...', flush=True); say(0.9, 'drawing')
    r = render(D, out_dir, every, change, upper, dark)
    r['subject'] = int(tid)
    json.dump(r, open(os.path.join(out_dir, 'selection.json'), 'w'), indent=1)
    n = sum(len(v['frames']) for v in r['shots'].values())
    print(f'done in {time.time() - t0:.0f} s: {n} sketches in {len(r["shots"])} shots -> {out_dir}')
    say(1.0, 'done')
    return out_dir, r


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video', nargs='+')
    ap.add_argument('--every', type=int, default=20, help='draw every N frames (20, 40, 60 ...)')
    ap.add_argument('--change', type=float, default=0, help='only when the silhouette changed by at least X %% (0 = off)')
    ap.add_argument('--upper', action='store_true', help='upper body only, open at the hips')
    ap.add_argument('--dark', action='store_true', help='white on black')
    ap.add_argument('--subject', default='auto', help="'auto', a person number from --people, or x,y@frame")
    ap.add_argument('--people', action='store_true', help='only find people and write VIDEO_people.jpg to choose from')
    ap.add_argument('--out', help='output folder (one video only)')
    a = ap.parse_args()
    for v in a.video:
        if a.people:
            work = os.path.splitext(v)[0] + '_work'
            if not os.path.exists(os.path.join(work, 'tracks.npz')): detect_track(v, work)
            P = people_sheet(work, v, os.path.splitext(v)[0] + '_people.jpg')
            print('\n'.join(f"#{p['id']}: frames {p['first']}-{p['last']}, seen in {p['seen']}" for p in P))
            continue
        run(v, subject=a.subject, every=a.every, change=a.change, upper=a.upper, dark=a.dark,
            out_dir=a.out if len(a.video) == 1 else None)
