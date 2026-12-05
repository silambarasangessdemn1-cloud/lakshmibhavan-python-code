FROM python:3.11-slim

WORKDIR /app

# MediaPipe's opencv-contrib-python wheel links against X11/GL shared libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libgomp1 \
    libgl1 \
    libxcb1 \
    libx11-6 \
    libxext6 \
    libxrender1 \
    libsm6 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ORT_DISABLE_ALL_LOGS=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    MODEL_PATH=/app/models/auraface-v1 \
    INSIGHTFACE_MODEL_NAME=auraface-v1 \
    ALLOW_PRETRAINED_AUTO_DOWNLOAD=false

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip check

# Supports BOTH deployment modes at the same canonical directory (/app/models/auraface-v1):
# 1. Docker image model inclusion: if ./models/auraface-v1/* is staged locally before `docker build`, COPY includes it.
# 2. Render Persistent Disk mounting: mount disk at /app/models (or custom MODEL_PATH) without auto-downloading weights.
COPY models /app/models
RUN mkdir -p /app/models/auraface-v1 /tmp/matplotlib \
    && chmod -R 755 /app/models \
    && echo "=== Docker Build Diagnostics: /app/models ===" \
    && ls -laR /app/models \
    && if [ ! -s /app/models/auraface-v1/glintr100.onnx ]; then \
         echo "WARNING: glintr100.onnx is missing in /app/models/auraface-v1 during build. Attach Render Persistent Disk at /app/models (MODEL_PATH=/app/models/auraface-v1) or stage weights in ./models/auraface-v1 before docker build."; \
       fi

COPY app ./app

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
