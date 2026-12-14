# Figure Sketch: web service

Author: Pranjal Singh Sesodia

Upload a video and pick the person to follow. The service then draws exact silhouettes and outlines of that person every few frames, for time and motion study. Next to each silhouette it can show the person's relative depth from the single camera (Depth Anything V2), coloured like a depth camera view, with everything else removed. You can download:

- a grid of every drawing, per style (silhouette, outline, cloud, charcoal, depth, silhouette + depth);
- every drawing as a separate PNG, in a ZIP;
- overlap sheets of all the drawings stacked on one page.

It runs on an ordinary CPU server. No GPU is needed.

## What is in this folder

| Path | What it is |
|---|---|
| `figure_sketch.py` | The drawing engine: person detection, tracking, pose, SAM 2 masks, drawings. It also works on its own from the command line. |
| `figure_service/` | The website and its API (FastAPI): `app.py` plus the page in `static/`. |
| `figure_service/Dockerfile`, `docker-compose.yml` | For hosting on a server. |
| `figure_service/DEPLOY.md` | Hosting guide: server size, HTTPS, access token, privacy, licences. |
| `install_*`, `start_*` | Set up and run on one computer without Docker. |
| `example_output.png` | A sample outline grid. |

The AI models (about 1 GB) are **not** included. They are downloaded once from their official sources by the install script, or during the Docker build.

## Option A: host on a server (Docker, recommended)

Run this from this folder:

```
docker compose -f figure_service/docker-compose.yml up -d --build
```

The site is then at `http://<server>:8800`. Put HTTPS in front of it and, if you like, set an access token. Both are covered in `figure_service/DEPLOY.md`.

## Option B: run on one computer

You need Python 3.11–3.13 and Git. Allow about 4 GB of disk space.

**Windows** (PowerShell, in this folder):

```
powershell -ExecutionPolicy Bypass -File install_windows.ps1
start_windows.bat
```

**Linux or macOS:**

```
bash install_linux.sh
bash start_linux.sh
```

Then open http://localhost:8800.

**Let other computers on your network use it.** Start it with `--host 0.0.0.0` instead of the start script:

```
.venv\Scripts\python.exe figure_service\app.py --host 0.0.0.0 --port 8800
```

Then others open `http://<this computer's IP address>:8800` (find the address with `ipconfig`). Allow Python through Windows Firewall when Windows asks, on private networks only. To require a password, set `FS_ACCESS_TOKEN` before starting (`$env:FS_ACCESS_TOKEN = "your-password"` in PowerShell) and share the link as `http://<address>:8800/?token=your-password`.

## Option C: Hugging Face Space (free, CPU)

`python packaging/build_space.py USER/SPACE` builds a Docker Space in `dist/hf-space` and uploads it (sign in first with `hf auth login`). Hugging Face builds it and downloads the models itself. The free Space has 2 CPUs, so a 30-second video takes about 10 to 20 minutes; it sleeps when unused and wakes on the next visit. To keep it private, add a secret `FS_ACCESS_TOKEN` in the Space settings and share the link as `https://USER-SPACE.hf.space/?token=<it>`.

## Using it

1. Upload a video. One fixed camera works best.
2. The service finds the people in it. Pick the one to follow.
3. Choose how often to draw (for example every 20 frames), then press Start. You can stop a run at any time; finished drawings are kept.
4. Download the grid, the separate PNGs, or the overlap sheets.

Speed on an 8-core laptop CPU: about 1 minute to find the people in a 30-second video, then about 3 seconds per drawing.

## Command line (no website)

```
python figure_sketch.py VIDEO --every 20
```

The results are written next to the video. Run `python figure_sketch.py -h` for all options.

## Licences

All models are free for commercial use:

- SAM 2.1 (Meta, Apache 2.0);
- RTMW-x pose and YOLOX-m HumanArt detector (OpenMMLab, Apache 2.0, run via rtmlib);
- Depth Anything V2 Small for the depth drawings (Apache 2.0; its code is in `third_party/depth_anything_v2` with its licence). The Base and Large versions are non-commercial and must not be swapped in.

No AGPL or non-commercial components are used. See `figure_service/DEPLOY.md` for details.
