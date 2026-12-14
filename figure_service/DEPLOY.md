# Hosting Figure Sketch as a web service

Author: Pranjal Singh Sesodia

The service is one Docker container. It serves the web page and the API, and processes one video at a time.

| | |
|---|---|
| Web page | upload → choose the person → options → results and ZIP download |
| API | `/api/...`, JSON. The page uses only this, so the client's own site can call it directly |
| Storage | `/data` volume. Each job folder holds the uploaded video, intermediate files and results. Everything is deleted after `FS_RETENTION_HOURS`, or at once with the page's Delete button |

## 1. Server

The service runs on the CPU; no GPU is needed. Any Linux VPS or cloud VM with Docker works:

| | Minimum | Recommended |
|---|---|---|
| CPU | 4 cores | 8 cores or more |
| Memory | 8 GB | 16 GB |
| Disk | 15 GB + videos | 40 GB |

Processing time grows with the video length and the number of drawings. Measured on an 8-core laptop CPU (Ryzen 7 7840HS) with a 31 s 1080p market video:

- finding people: about 15 video frames per second (1 minute for this clip, 2 minutes per minute of video);
- drawings: about 3.5 s each including the joints (46 drawings in about 2.7 minutes).

So plan on roughly 7–8 minutes per minute of video at a drawing every 20 frames. Videos are processed one at a time; others wait in a queue and the page shows their place. Drawing every 40 or 60 frames is proportionally faster. Any waiting or running job can be stopped from the page (or `POST /api/jobs/<id>/stop`); finished drawings are kept, so pressing "Make the drawings" again continues where it stopped.

The service uses every CPU core by itself. Settings for tuning:

| Variable | Default | Meaning |
|---|---|---|
| `FS_THREADS` | 3/4 of the CPU threads (all for SAM) | threads per model |
| `FS_DET_STRIDE` | about 15 detections per second | run the person detector on every Nth frame; boxes in between are interpolated |
| `FS_BF16` | 1 | half-precision maths for SAM on CPUs that support it (AMD Zen 4, Intel Sapphire Rapids and newer); set 0 to turn off |

A server CPU with AVX-512 bfloat16 support (AMD EPYC Genoa or newer, Intel Xeon 4th gen or newer) gets the full speed-up. Older CPUs still work, about 1.6x slower on the drawing step.

A normal web host (shared hosting, WordPress hosting) cannot run it: it needs a VPS where Docker can run. The client's website links to it, or embeds it, on its own subdomain.

## 2. Build and run

From the folder that contains `figure_sketch.py` and `figure_service/`:

```bash
export FS_ACCESS_TOKEN=$(openssl rand -hex 24)     # optional, see "Access" below
docker compose -f figure_service/docker-compose.yml up -d --build
curl http://127.0.0.1:8800/api/health              # {"ok":true,"device":"cpu",...}
```

The build downloads about 650 MB of model files from Meta and OpenMMLab once. The container restarts by itself after a reboot.

Settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `FS_RETENTION_HOURS` | 72 | delete each job this long after its last activity |
| `FS_MAX_UPLOAD_MB` | 2048 | largest upload |
| `FS_MAX_MINUTES` | 30 | longest video |
| `FS_ACCESS_TOKEN` | empty | if set, every API call needs it (see below) |

## 3. Put it on the client's domain (HTTPS)

Point a subdomain, e.g. `sketch.clientsite.com`, at the server. Put a web server in front of the container. With Caddy, which gets HTTPS certificates automatically:

```
sketch.clientsite.com {
    request_body { max_size 2GB }
    reverse_proxy 127.0.0.1:8800
}
```

With nginx: `client_max_body_size 2g;`, `proxy_read_timeout 600s;` and `proxy_pass http://127.0.0.1:8800;`, plus a certificate from Let's Encrypt.

The client's main website can then do any of these:

- link to `https://sketch.clientsite.com`;
- embed it with `<iframe src="https://sketch.clientsite.com" style="width:100%;height:1400px;border:0"></iframe>`;
- build its own pages on the API (endpoints listed in `app.py`).

## 4. Access

There are no user accounts in the service itself. Choose one of:

- **Open:** anyone with the address can use it. This is fine for an internal or invite-only address.
- **Shared token:** set `FS_ACCESS_TOKEN`. The API then needs `Authorization: Bearer <token>`, or `?token=<token>` in the page address (`https://sketch.clientsite.com/?token=...`). Good for a team.
- **The client's own login:** put the service behind the website's login, for example a reverse-proxy auth check or an identity-aware proxy such as Cloudflare Access. Needed if the public should sign up or pay. Ask for this as a separate piece of work.

## 5. Licences of what is inside

| Part | Licence | Commercial hosting |
|---|---|---|
| SAM 2.1 code and weights (Meta) | Apache 2.0 | yes |
| RTMW-x pose and YOLOX-m HumanArt detector (OpenMMLab, via rtmlib) | Apache 2.0 | yes, see note |
| Depth Anything V2 **Small** code and weights (depth drawings) | Apache 2.0 | yes (Base and Large are CC BY-NC 4.0: do not use) |
| PyTorch, ONNX Runtime, OpenCV, NumPy, SciPy, FastAPI | BSD / MIT / Apache 2.0 | yes |
| Tracker, outline and drawing code (this project) | the client's | yes |

Removed on purpose:

- **Ultralytics YOLO.** It is AGPL-3.0. A hosted service using it must publish its source to every user, or buy a licence.
- **AlphaPose.** Its licence is non-commercial only.

**Note for the client's legal check:** the RTMW and HumanArt weights are released under Apache 2.0. They were trained on public research datasets, some of which carry their own terms. This is common to nearly all pose models and is usually treated as acceptable, but a commercial service should have it confirmed. If needed, the pose step can be swapped for Google's MediaPipe Pose (Apache 2.0, trained on Google's own data), with some loss of accuracy on hands and crouched poses.

## 6. Privacy

Videos of markets show bystanders who have not agreed to be recorded. Under India's DPDP Act 2023 and similar laws, the client should:

- tell users what happens to uploads (the page footer says they are deleted automatically);
- keep `FS_RETENTION_HOURS` short;
- serve the service only over HTTPS;
- not keep or reuse uploaded videos for anything else without consent.

The outputs contain only drawn shapes, never the video picture.
