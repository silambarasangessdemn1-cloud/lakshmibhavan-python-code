FROM python:3.11-slim

WORKDIR /app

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

ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ORT_DISABLE_ALL_LOGS=1 \
    MODEL_PATH=/app/models/auraface-v1 \
    INSIGHTFACE_MODEL_NAME=auraface-v1 \
    ALLOW_PRETRAINED_AUTO_DOWNLOAD=false

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Do NOT auto-download or bake weights during image build.
# Supply AuraFace-v1 files via Render Persistent Disk (e.g. MODEL_PATH=/var/data/models/auraface-v1)
# or bind mount into /app/models/auraface-v1.
RUN mkdir -p /app/models/auraface-v1 /var/data/models/auraface-v1

COPY app ./app

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
