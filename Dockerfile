FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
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
    ORT_DISABLE_ALL_LOGS=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bundle lightweight InsightFace buffalo_sc ONNX weights (~16 MB total for 512 MiB Render tier)
RUN mkdir -p /app/models/models/buffalo_sc \
    && curl -fsSL --retry 3 --retry-delay 2 -o /app/models/models/buffalo_sc/det_500m.onnx https://huggingface.co/deepghs/insightface/resolve/main/buffalo_s/det_500m.onnx \
    && curl -fsSL --retry 3 --retry-delay 2 -o /app/models/models/buffalo_sc/w600k_mbf.onnx https://huggingface.co/deepghs/insightface/resolve/main/buffalo_s/w600k_mbf.onnx \
    && test -s /app/models/models/buffalo_sc/det_500m.onnx \
    && test -s /app/models/models/buffalo_sc/w600k_mbf.onnx \
    && python -c "from insightface.app import FaceAnalysis; app = FaceAnalysis(name='buffalo_sc', root='/app/models', allowed_modules=['detection', 'recognition'], providers=['CPUExecutionProvider']); app.prepare(ctx_id=-1, det_size=(320, 320)); print('buffalo_sc loaded:', list(app.models.keys()))"

COPY app ./app

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
