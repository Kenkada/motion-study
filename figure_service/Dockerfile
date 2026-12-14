# Author: Pranjal Singh Sesodia
# Figure Sketch web service. Build from the folder ABOVE this one (it needs figure_sketch.py):
#   docker build -f figure_service/Dockerfile -t figure-sketch .
#   docker run -p 8800:8800 -v fs-data:/data figure-sketch
# Runs on the CPU only; no GPU needed.
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 SAM2_BUILD_CUDA=0 \
    FS_DATA=/data FS_RETENTION_HOURS=72 FS_MAX_UPLOAD_MB=2048 FS_MAX_MINUTES=30
RUN apt-get update && apt-get install -y --no-install-recommends git libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY figure_service/requirements.txt figure_service/requirements.txt
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r figure_service/requirements.txt \
 && pip install --no-cache-dir --no-deps rtmlib \
 && pip install --no-cache-dir setuptools wheel \
 && pip install --no-cache-dir --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"

COPY figure_service/fetch_models.py figure_service/fetch_models.py
RUN python figure_service/fetch_models.py /app/models

COPY figure_sketch.py ./
COPY third_party/ third_party/
COPY figure_service/ figure_service/

RUN useradd -m app && mkdir -p /data && chown app /data
USER app
VOLUME /data
EXPOSE 8800
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8800/api/health')" || exit 1
CMD ["python", "figure_service/app.py", "--host", "0.0.0.0", "--port", "8800"]
