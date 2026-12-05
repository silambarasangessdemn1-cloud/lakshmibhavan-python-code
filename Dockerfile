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

# Create target mount points cleanly without auto-downloading weights or creating placeholder files.
# On Render, attach a Persistent Disk at /var/data/models, set MODEL_PATH=/var/data/models/auraface-v1,
# and place verified glintr100.onnx, face_landmarker.task, and LICENSE.md inside it.
RUN mkdir -p /app/models/auraface-v1 /var/data/models/auraface-v1 /tmp/matplotlib \
    && chmod 755 /app/models /app/models/auraface-v1 /var/data/models /var/data/models/auraface-v1

COPY app ./app

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
