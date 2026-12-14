# Author: Pranjal Singh Sesodia
"""Build the shareable zip of the Figure Sketch web service into ../dist.

    python packaging/build_package.py [example_grid.png]

Copies only what is needed to run (no videos, jobs or models: the models are downloaded at setup),
writes zip paths with '/' so it unpacks the same on Windows, Linux and macOS, and marks the .sh
scripts executable."""
import datetime, os, shutil, sys, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = 'figure-sketch-service'
DIST = os.path.join(ROOT, 'dist'); OUT = os.path.join(DIST, NAME)
FILES = ['figure_sketch.py', '.dockerignore'] + [os.path.join('figure_service', f) for f in (
    'app.py', 'fetch_models.py', 'requirements.txt', 'Dockerfile', 'docker-compose.yml', 'DEPLOY.md', '.dockerignore')]

shutil.rmtree(OUT, ignore_errors=True); os.makedirs(os.path.join(OUT, 'figure_service'))
for f in FILES: shutil.copy2(os.path.join(ROOT, f), os.path.join(OUT, f))
shutil.copytree(os.path.join(ROOT, 'figure_service', 'static'), os.path.join(OUT, 'figure_service', 'static'))
shutil.copytree(os.path.join(ROOT, 'third_party'), os.path.join(OUT, 'third_party'), ignore=shutil.ignore_patterns('__pycache__'))
for f in os.listdir(os.path.dirname(__file__)):
    if f != os.path.basename(__file__) and not f.startswith('.'):
        shutil.copy2(os.path.join(os.path.dirname(__file__), f), os.path.join(OUT, f))
for f in ('install_linux.sh', 'start_linux.sh'):  # Unix line endings, or bash fails
    p = os.path.join(OUT, f); open(p, 'wb').write(open(p, 'rb').read().replace(b'\r\n', b'\n'))
if len(sys.argv) > 1: shutil.copy2(sys.argv[1], os.path.join(OUT, 'example_output.png'))

zp = os.path.join(DIST, f'{NAME}_{datetime.date.today():%Y-%m-%d}.zip')
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT):
        for f in sorted(files):
            p = os.path.join(root, f); arc = os.path.relpath(p, DIST).replace(os.sep, '/')
            zi = zipfile.ZipInfo.from_file(p, arc); zi.compress_type = zipfile.ZIP_DEFLATED
            if f.endswith('.sh'): zi.external_attr = 0o755 << 16
            z.writestr(zi, open(p, 'rb').read())
print(zp, os.path.getsize(zp) // 1000, 'KB')
