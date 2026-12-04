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

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bundle commercially permissive Apache-2.0 AuraFace-v1 ONNX weights (detection + recognition)
RUN mkdir -p /app/models/models/auraface-v1 \
    && curl -fsSL --retry 3 --retry-delay 2 -o /app/models/models/auraface-v1/LICENSE.md https://huggingface.co/fal/AuraFace-v1/resolve/main/LICENSE.md \
    && curl -fsSL --retry 3 --retry-delay 2 -o /app/models/models/auraface-v1/scrfd_10g_bnkps.onnx https://huggingface.co/fal/AuraFace-v1/resolve/main/scrfd_10g_bnkps.onnx \
    && curl -fsSL --retry 3 --retry-delay 2 -o /app/models/models/auraface-v1/glintr100.onnx https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx \
    && test -s /app/models/models/auraface-v1/scrfd_10g_bnkps.onnx \
    && test -s /app/models/models/auraface-v1/glintr100.onnx \
    && python -c "from insightface.app import FaceAnalysis; app = FaceAnalysis(name='auraface-v1', root='/app/models', allowed_modules=['detection', 'recognition'], providers=['CPUExecutionProvider']); app.prepare(ctx_id=-1, det_size=(640, 640)); print('AuraFace-v1 loaded:', list(app.models.keys()))"

COPY app ./app

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
