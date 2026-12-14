# Author: Pranjal Singh Sesodia
"""Builds the Hugging Face Space (Docker, free CPU) for the Figure Sketch service in dist/hf-space.

    python packaging/build_space.py              # build the folder only
    python packaging/build_space.py USER/SPACE   # build and upload (needs `hf auth login` first)

The models are downloaded from their official sources while the Space builds, so the upload is small.
Set a Space secret FS_ACCESS_TOKEN to make the site private: share the link as  ...hf.space/?token=<it>
"""
import os, re, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'dist', 'hf-space')

shutil.rmtree(OUT, ignore_errors=True); os.makedirs(os.path.join(OUT, 'figure_service'))
shutil.copy2(os.path.join(ROOT, 'figure_sketch.py'), OUT)
for f in ('app.py', 'fetch_models.py', 'requirements.txt'):
    shutil.copy2(os.path.join(ROOT, 'figure_service', f), os.path.join(OUT, 'figure_service', f))
shutil.copytree(os.path.join(ROOT, 'figure_service', 'static'), os.path.join(OUT, 'figure_service', 'static'))
shutil.copytree(os.path.join(ROOT, 'third_party'), os.path.join(OUT, 'third_party'), ignore=shutil.ignore_patterns('__pycache__'))

# the service's Dockerfile, adjusted for Spaces: user id 1000, port 7860, shorter limits for 2 CPUs
d = open(os.path.join(ROOT, 'figure_service', 'Dockerfile'), encoding='utf-8').read().replace('\r\n', '\n')
d = re.sub(r'# Figure Sketch web service\..*?# Runs on the CPU only; no GPU needed\.\n',
           '# Figure Sketch web service on a Hugging Face Space (Docker, CPU only).\n', d, flags=re.S)
d = d.replace('FS_RETENTION_HOURS=72 FS_MAX_UPLOAD_MB=2048 FS_MAX_MINUTES=30',
              'FS_RETENTION_HOURS=24 FS_MAX_UPLOAD_MB=500 FS_MAX_MINUTES=5')
d = d.replace('RUN useradd -m app', 'RUN useradd -m -u 1000 app')
d = d.replace('VOLUME /data\n', '').replace('8800', '7860')
d = re.sub(r'HEALTHCHECK .*\n', '', d)
for must in ('-u 1000', '7860', 'FS_MAX_MINUTES=5'): assert must in d, must
open(os.path.join(OUT, 'Dockerfile'), 'w', newline='\n').write(d)

open(os.path.join(OUT, 'README.md'), 'w', newline='\n', encoding='utf-8').write('''---
title: Figure Sketch
emoji: 🧍
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Silhouettes, outlines and depth of one person for motion study
---

# Figure Sketch

Author: Pranjal Singh Sesodia

Upload a video, choose the person, and get exact silhouettes, outlines, area covered, charcoal
drawings and the person's relative depth every few frames, for time and motion study.

Runs on the CPU (YOLOX-m HumanArt, RTMW-x, SAM 2.1, Depth Anything V2 Small; all Apache 2.0).
On the free 2-CPU Space a 30-second video takes about 10 to 20 minutes. Videos up to 5 minutes
and 500 MB; uploads and results are deleted after 24 hours.

Source: https://github.com/Kenkada/motion-study
''')
print('built', OUT)

if len(sys.argv) > 1:
    from huggingface_hub import HfApi
    api = HfApi(); repo = sys.argv[1]
    api.create_repo(repo, repo_type='space', space_sdk='docker', exist_ok=True)
    api.upload_folder(folder_path=OUT, repo_id=repo, repo_type='space', delete_patterns=['*'],
                      commit_message='Figure Sketch pre-final 2')
    print('uploaded: https://huggingface.co/spaces/' + repo)
