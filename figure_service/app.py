# Author: Pranjal Singh Sesodia
"""Figure Sketch web service: upload a video, choose the person, get exact silhouettes, outlines
and covered-area drawings for time-and-motion study.

    python app.py                       # http://127.0.0.1:8800
    python app.py --host 0.0.0.0 --port 8800

Settings (environment variables):
    FS_DATA            folder for jobs (default ./data)
    FS_MAX_UPLOAD_MB   largest accepted upload (default 2048)
    FS_MAX_MINUTES     longest accepted video (default 30)
    FS_RETENTION_HOURS uploaded videos and results are deleted after this (default 72)
    FS_ACCESS_TOKEN    if set, every /api call needs header  Authorization: Bearer <token>
                       (or ?token=<token> on links), so only the client's site can use it
"""
from __future__ import annotations

import argparse, io, json, os, queue, re, shutil, sys, threading, time, traceback, uuid, zipfile
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # figure_sketch.py lives one folder up (and in the image root)
import figure_sketch as FS  # noqa: E402

DATA = Path(os.environ.get('FS_DATA', HERE / 'data')).resolve()
MAX_MB = float(os.environ.get('FS_MAX_UPLOAD_MB', 2048))
MAX_MIN = float(os.environ.get('FS_MAX_MINUTES', 30))
KEEP_H = float(os.environ.get('FS_RETENTION_HOURS', 72))
TOKEN = os.environ.get('FS_ACCESS_TOKEN', '')
DATA.mkdir(parents=True, exist_ok=True)
JOB_ID = re.compile(r'^[a-f0-9]{16}$')

app = FastAPI(title='Figure Sketch', docs_url=None, redoc_url=None)
work_q: 'queue.Queue[tuple[str, str]]' = queue.Queue()
lock = threading.Lock()
stop_flags: set = set()       # jobs asked to stop
delete_after_stop: set = set()  # ...and then be deleted


class Stopped(Exception):
    pass


# ---------------------------------------------------------------- job state on disk
def jdir(jid: str) -> Path:
    if not JOB_ID.match(jid): raise HTTPException(404, 'no such job')
    d = DATA / jid
    if not d.exists(): raise HTTPException(404, 'no such job (it may have expired)')
    return d


def state(jid: str) -> dict:
    return json.loads((DATA / jid / 'job.json').read_text())


def save(jid: str, **kw) -> dict:
    with lock:
        p = DATA / jid / 'job.json'
        s = json.loads(p.read_text()) if p.exists() else {}
        s.update(kw); s['updated'] = time.time()
        tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(s)); tmp.replace(p)
        return s


# ---------------------------------------------------------------- worker (one job at a time: one GPU)
def worker():
    while True:
        jid, task = work_q.get()
        try:
            d = DATA / jid
            if not d.exists(): continue
            s = state(jid); video = str(d / s['video'])
            if s['status'] in ('stopped', 'choose_subject', 'done', 'error') and jid not in stop_flags: continue  # stopped while waiting
            def prog(f, msg, jid=jid):
                if jid in stop_flags: raise Stopped()
                save(jid, progress=round(float(f), 3), message=msg)
            if task == 'people':
                save(jid, status='finding_people', progress=0, message='finding people')
                FS.detect_track(video, str(d / 'work'), progress=prog)
                P = FS.people(str(d / 'work'))
                if not P:
                    save(jid, status='error', message='No person was found in this video.'); continue
                for p in P[:16]: _person_crop(video, p, d / 'people' / f"{p['id']}.jpg")
                save(jid, status='choose_subject', progress=1, message='choose the person to follow', people=P[:16])
            elif task == 'run':
                o = s['options']; save(jid, status='running', progress=0, message='starting')
                out = d / 'out'
                if out.exists(): shutil.rmtree(out)
                _, r = FS.run(video, work=str(d / 'work'), subject=o['subject'], every=o['every'], change=o['change'],
                              upper=o['upper'], dark=o['dark'], out_dir=str(out), progress=prog)
                save(jid, status='done', progress=1, message='done', result=_result_index(out, r), stopped=False)
        except Stopped:
            if jid in delete_after_stop: shutil.rmtree(DATA / jid, ignore_errors=True)
            elif task == 'run': save(jid, status='choose_subject', progress=0, message='stopped; finished frames are kept', stopped=True)
            else: save(jid, status='stopped', progress=0, message='stopped')
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            save(jid, status='error', message=f'Processing failed: {e}')
        finally:
            stop_flags.discard(jid); delete_after_stop.discard(jid)
            work_q.task_done()


def _person_crop(video, p, path: Path):
    path.parent.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, p['frame']); ok, img = cap.read()
    if not ok: return
    x0, y0, x1, y1 = map(int, p['box']); pad = int(0.08 * (y1 - y0))
    c = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    s = 360 / max(c.shape[:2]); cv2.imwrite(str(path), cv2.resize(c, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 85])


def _result_index(out: Path, r: dict) -> dict:
    shots = []
    for s, v in sorted(r['shots'].items(), key=lambda kv: int(kv[0])):
        shots.append(dict(shot=int(s), sheets={k: f'sheet/{k}_shot{s}.png' for k in ('sketch', 'cloud', 'both')
                                                if (out / f'{k}_shot{s}.png').exists()},
                          frames=[dict(frame=f, t=t, files={k: f'frames/f{f:05d}_{k}.png' for k in ('silhouette', 'line', 'cloud', 'charcoal', 'depth', 'pair')
                                                              if (out / 'frames' / f'f{f:05d}_{k}.png').exists()})
                                  for f, t in zip(v['frames'], v['seconds'])]))
    grids = {k: f'sheet/grid_{k}.png' for k in ('silhouette', 'line', 'cloud', 'charcoal', 'depth', 'pair') if (out / f'grid_{k}.png').exists()}
    return dict(subject=r.get('subject'), fps=r['fps'], every=r['every'], change=r['change'], shots=shots, grids=grids)


def janitor():
    while True:
        cut = time.time() - KEEP_H * 3600
        for d in DATA.iterdir():
            try:
                if d.is_dir() and JOB_ID.match(d.name) and (d / 'job.json').exists() and state(d.name).get('updated', 0) < cut:
                    shutil.rmtree(d, ignore_errors=True)
            except Exception:  # noqa: BLE001
                pass
        time.sleep(1800)


# ---------------------------------------------------------------- access control
@app.middleware('http')
async def auth(request: Request, call_next):
    if TOKEN and request.url.path.startswith('/api/'):
        got = request.headers.get('authorization', '').removeprefix('Bearer ').strip() or request.query_params.get('token', '')
        if got != TOKEN: return JSONResponse({'detail': 'not authorised'}, 401)
    return await call_next(request)


# ---------------------------------------------------------------- API
@app.middleware('http')
async def no_stale_page(request: Request, call_next):
    r = await call_next(request)
    if not request.url.path.startswith('/api/'): r.headers['Cache-Control'] = 'no-cache'  # always check for a newer page
    return r


@app.get('/api/health')
def health():
    return dict(ok=True, device=FS.device(), queue=work_q.qsize())


@app.post('/api/jobs')
async def create(video: UploadFile = File(...)):
    ext = Path(video.filename or 'video.mp4').suffix.lower()
    if ext not in ('.mp4', '.mov', '.m4v', '.avi', '.mkv', '.webm'): raise HTTPException(400, 'Please upload a video file (MP4, MOV, AVI, MKV or WebM).')
    jid = uuid.uuid4().hex[:16]; d = DATA / jid; d.mkdir()
    dst = d / f'video{ext}'; size = 0
    with dst.open('wb') as f:
        while chunk := await video.read(1 << 20):
            size += len(chunk)
            if size > MAX_MB * 1e6:
                f.close(); shutil.rmtree(d, ignore_errors=True); raise HTTPException(413, f'The video is larger than {MAX_MB:.0f} MB.')
            f.write(chunk)
    cap = cv2.VideoCapture(str(dst)); n, fps, w, h = cap.get(7), cap.get(5) or 30, int(cap.get(3)), int(cap.get(4)); cap.release()
    if n <= 0 or w <= 0:
        shutil.rmtree(d, ignore_errors=True); raise HTTPException(400, 'This file could not be read as a video.')
    if n / fps > MAX_MIN * 60:
        shutil.rmtree(d, ignore_errors=True); raise HTTPException(400, f'The video is longer than {MAX_MIN:.0f} minutes.')
    save(jid, id=jid, created=time.time(), status='queued', queued_at=time.time(), progress=0, message='waiting in line', video=dst.name,
         name=Path(video.filename or 'video').name[:120], info=dict(frames=int(n), fps=round(fps, 2), width=w, height=h, seconds=round(n / fps, 1)))
    work_q.put((jid, 'people'))
    return state(jid)


@app.get('/api/jobs/{jid}')
def get_job(jid: str):
    jdir(jid); s = state(jid)
    if s['status'] == 'queued':  # jobs working now, plus those waiting since earlier
        ahead = 0
        for d in DATA.iterdir():
            if d.name == jid or not (d / 'job.json').exists(): continue
            try: o = state(d.name)
            except Exception: continue  # noqa: BLE001
            if o['status'] in ('finding_people', 'running') or (o['status'] == 'queued' and o.get('queued_at', 0) < s.get('queued_at', 0)): ahead += 1
        s['ahead'] = ahead
    return s


@app.get('/api/jobs/{jid}/people/{pid}.jpg')
def person_img(jid: str, pid: int):
    p = jdir(jid) / 'people' / f'{int(pid)}.jpg'
    if not p.exists(): raise HTTPException(404)
    return FileResponse(p, media_type='image/jpeg')


@app.get('/api/jobs/{jid}/frame/{n}.jpg')
def frame_img(jid: str, n: int, width: int = 960):
    """A frame of the video with every person's box and number, for choosing by clicking."""
    d = jdir(jid); s = state(jid)
    cap = cv2.VideoCapture(str(d / s['video'])); cap.set(cv2.CAP_PROP_POS_FRAMES, int(n)); ok, img = cap.read()
    if not ok: raise HTTPException(404)
    sc = min(1.0, width / img.shape[1]); img = cv2.resize(img, None, fx=sc, fy=sc)
    return Response(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes(), media_type='image/jpeg')


@app.get('/api/jobs/{jid}/boxes/{n}')
def frame_boxes(jid: str, n: int):
    import numpy as np
    d = jdir(jid); z = np.load(d / 'work' / 'tracks.npz'); R = z['rows']; r = R[R[:, 0] == int(n)]
    return [dict(id=int(q[1]), box=[round(float(v), 1) for v in q[2:6]], score=round(float(q[6]), 2)) for q in r]


class RunOptions(BaseModel):
    subject: int = Field(..., description='person number')
    every: int = Field(20, ge=1, le=600)
    change: float = Field(0, ge=0, le=100)
    upper: bool = False
    dark: bool = False


@app.post('/api/jobs/{jid}/run')
def start(jid: str, o: RunOptions):
    jdir(jid); s = state(jid)
    if s['status'] in ('queued', 'finding_people', 'running'): raise HTTPException(409, 'This job is still working.')
    if 'people' not in s: raise HTTPException(409, 'People have not been found yet.')
    save(jid, status='queued', queued_at=time.time(), progress=0, message='waiting in line', options=o.model_dump(), result=None)
    work_q.put((jid, 'run'))
    return state(jid)


@app.post('/api/jobs/{jid}/stop')
def stop(jid: str):
    """Stop a job that is waiting or working. Finding people starts over next time; making the
    drawings keeps every frame already finished, so running it again continues from there."""
    jdir(jid); s = state(jid)
    if s['status'] == 'queued':  # not started yet: the worker will skip it
        if s.get('people'): return save(jid, status='choose_subject', progress=0, message='stopped', stopped=True)
        return save(jid, status='stopped', progress=0, message='stopped')
    if s['status'] in ('finding_people', 'running'):
        stop_flags.add(jid); return save(jid, message='stopping…')
    return s


@app.post('/api/jobs/{jid}/people')
def find_people_again(jid: str):
    jdir(jid); s = state(jid)
    if s['status'] != 'stopped': raise HTTPException(409, 'Only a stopped job can be started again.')
    save(jid, status='queued', queued_at=time.time(), progress=0, message='waiting in line'); work_q.put((jid, 'people'))
    return state(jid)


@app.get('/api/jobs/{jid}/files/{kind}/{name}')
def result_file(jid: str, kind: str, name: str):
    d = jdir(jid) / 'out'
    if kind == 'sheet': p = d / name
    elif kind == 'frames': p = d / 'frames' / name
    else: raise HTTPException(404)
    if not re.fullmatch(r'[\w.\-]+\.png', name) or not p.exists(): raise HTTPException(404)
    return FileResponse(p, media_type='image/png')


STYLES = ('silhouette', 'line', 'cloud', 'charcoal', 'depth', 'pair')


@app.get('/api/jobs/{jid}/download.zip')
def download(jid: str, style: str = ''):
    """Everything, or with ?style= only that style's drawings (one PNG each) and its grid."""
    d = jdir(jid) / 'out'
    if not d.exists(): raise HTTPException(404, 'No results yet.')
    if style and style not in STYLES: raise HTTPException(400, 'unknown style')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as z:  # PNGs are already compressed
        for p in sorted(d.rglob('*')):
            if not p.is_file(): continue
            if style and not (p.name.endswith(f'_{style}.png') or p.name == 'selection.json'): continue
            z.write(p, p.relative_to(d).as_posix())
    buf.seek(0); name = re.sub(r'[^\w.-]+', '_', Path(state(jid).get('name', 'video')).stem) or 'video'
    return StreamingResponse(buf, media_type='application/zip',
                             headers={'Content-Disposition': f'attachment; filename="{name}_{style or "all"}.zip"'})


@app.delete('/api/jobs/{jid}')
def delete(jid: str):
    d = jdir(jid); s = state(jid)
    if s['status'] in ('finding_people', 'running'):  # stop it first; the worker deletes it
        delete_after_stop.add(jid); stop_flags.add(jid); save(jid, message='stopping…')
        return dict(deleted=jid)
    shutil.rmtree(d, ignore_errors=True)
    return dict(deleted=jid)


app.mount('/', StaticFiles(directory=HERE / 'static', html=True), name='static')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=8800)
    a = ap.parse_args()
    # jobs interrupted by a restart: start them again
    for d in DATA.iterdir():
        if (d / 'job.json').exists():
            s = state(d.name)
            if s['status'] in ('queued', 'running') and s.get('options') and s.get('people'): work_q.put((d.name, 'run'))
            elif s['status'] in ('queued', 'finding_people'): work_q.put((d.name, 'people'))
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=janitor, daemon=True).start()
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == '__main__':
    main()
