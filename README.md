# Private AuraFace-v1 Face Recognition Microservice

This Python 3 FastAPI service performs server-side face detection, passive texture/frequency PAD checks, L2-normalized 512-D AuraFace-v1 embedding extraction, and cosine similarity candidate matching for Shree Lakshmi Bhavan Attendance Manager.

> **Security Rule:** Keep this service behind the Node.js backend (`X-API-Key` header required). Never expose `/api/v1/enroll` or `/api/v1/recognize` directly to browsers, and never commit `.onnx` weights to GitHub.

---

## Exact Required Model Files (`fal/AuraFace-v1`, Apache-2.0)

Place these exact files directly inside the single directory configured by `MODEL_PATH`:

- `scrfd_10g_bnkps.onnx` — SCRFD face & 5-keypoint detector (`[N, 3, H, W]` input)
- `glintr100.onnx` — AuraFace-v1 ResNet100 ArcFace recognition model (`[N, 3, 112, 112]` input -> `[N, 512]` 512-D embedding)
- `LICENSE.md` — Apache License 2.0 license text verified at startup

Restricted non-commercial packs (`buffalo_l`, `buffalo_s`, `buffalo_sc`, `antelopev2`) and automatic weight downloads are explicitly disabled.

---

## Directory Structure (Single `MODEL_PATH`, Zero Duplicate Nesting)

### Local Development (`MODEL_PATH=./models/auraface-v1`)

```text
face-recognition-service/
├── app/
├── models/
│   └── auraface-v1/
│       ├── LICENSE.md
│       ├── scrfd_10g_bnkps.onnx
│       └── glintr100.onnx
├── Dockerfile
└── requirements.txt
```

### Render Persistent Disk (`MODEL_PATH=/var/data/models/auraface-v1`)

- **Mount Path on Render Disk:** `/var/data/models`
- **Model Directory inside Disk:** `/var/data/models/auraface-v1/`
  - `/var/data/models/auraface-v1/LICENSE.md`
  - `/var/data/models/auraface-v1/scrfd_10g_bnkps.onnx`
  - `/var/data/models/auraface-v1/glintr100.onnx`

---

## Render Deployment & Environment Variables

1. **Instance Size:** AuraFace-v1 (`glintr100.onnx` ~261 MB + `scrfd_10g_bnkps.onnx` ~17 MB + ONNX Runtime) requires **> 512 MiB RAM** (use a Render **Standard / 2 GB RAM** instance or higher to avoid startup OOM kills).
2. **Persistent Disk:** Attach a Render Disk with **Mount Path** `/var/data/models` (1 GB+ size).
3. **Environment Variables on Render:**
   - `ENVIRONMENT=production`
   - `MODEL_PATH=/var/data/models/auraface-v1`
   - `INSIGHTFACE_MODEL_NAME=auraface-v1`
   - `INSIGHTFACE_MODEL_VERSION=1.0`
   - `INSIGHTFACE_DET_SIZE=640`
   - `EXPECTED_EMBEDDING_DIM=512`
   - `REQUIRE_COMMERCIAL_LICENSE=true`
   - `ALLOW_PRETRAINED_AUTO_DOWNLOAD=false`
   - `RECOGNITION_API_KEY=<matching Node backend FACE_RECOGNITION_API_KEY>`
4. **Upload Weights to Persistent Disk (via Render Shell):**
   ```bash
   mkdir -p /var/data/models/auraface-v1
   # Download Apache-2.0 fal/AuraFace-v1 weights manually into /var/data/models/auraface-v1
   ```
5. **Health & Readiness Endpoints:**
   - `GET /health` — Service liveness probe (`200 OK`, includes `modelLoaded`, `modelPath`, `embeddingDim`, `licenseVerified`).
   - `GET /ready` — Strict model readiness probe (`200 OK` only when AuraFace ONNX weights are loaded and validated; `503 Service Unavailable` otherwise).
   - `POST /api/v1/enroll` & `POST /api/v1/recognize` — Return `503 Service Unavailable` when the model is unavailable.

---

## Local Setup & Testing (Python 3.10–3.12)

```bash
cd face-recognition-service
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
pytest -q
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
```
