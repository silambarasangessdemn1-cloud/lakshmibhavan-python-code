# Private AuraFace-v1 + MediaPipe Face Recognition Service

This FastAPI microservice separates commercial-safe face detection from face recognition:

1. **Detection & 5-Point Landmarks:** Google MediaPipe `FaceLandmarker` (`face_landmarker.task`, **Apache-2.0**)
2. **Alignment & Preprocessing:** 5-point similarity warp (`112x112` ArcFace template) + RGB normalization `[-1, 1]`
3. **Recognition Embeddings:** `fal/AuraFace-v1` `glintr100.onnx` (**Apache-2.0**) via ONNX Runtime (`512-D` L2-normalized vectors)

`scrfd_10g_bnkps.onnx`, `buffalo_l`, `buffalo_s`, `buffalo_sc`, and automatic model downloads are **disabled and not required**.

---

## Model Licensing & SHA-256 Checksums

| File | Component | License | Expected SHA-256 |
| --- | --- | --- | --- |
| `glintr100.onnx` | AuraFace-v1 ResNet100 recognition | Apache-2.0 (`fal/AuraFace-v1`) | `a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60` |
| `face_landmarker.task` | MediaPipe FaceLandmarker + iris/mouth/nose | Apache-2.0 (Google MediaPipe) | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `LICENSE.md` | AuraFace-v1 license verification file | Apache-2.0 | Verified at startup (`Apache License ... 2.0`) |

---

## Directory Structure (`MODEL_PATH`)

```text
/app/models/                       # Render Persistent Disk Mount Path OR Docker COPY target (./models locally)
└── auraface-v1/                   # MODEL_PATH=/app/models/auraface-v1
    ├── LICENSE.md
    ├── face_landmarker.task
    └── glintr100.onnx
```

---

## Render Deployment & Persistent Disk Configuration

See [render.yaml](./render.yaml):

- **Plan:** `standard` (2 GB+ RAM required for `glintr100.onnx` ~261 MB + MediaPipe runtime)
- **Persistent Disk:** Mount Path `/app/models` (2 GB)
- **Key Environment Variables:**
  - `ENVIRONMENT=production`
  - `MODEL_PATH=/app/models/auraface-v1`
  - `ALLOW_PRETRAINED_AUTO_DOWNLOAD=false`
  - `REQUIRE_COMMERCIAL_LICENSE=true`
  - `VERIFY_MODEL_SHA256=true`
  - `RECOGNITION_API_KEY=<matching backend FACE_RECOGNITION_API_KEY>`
- **Upload Model Files to Persistent Disk (via Render Shell) or Include in Docker Build:**
  - **Render Persistent Disk:** Attach a Render Disk at `/app/models`, set `MODEL_PATH=/app/models/auraface-v1`, copy `glintr100.onnx`, `face_landmarker.task`, and `LICENSE.md` into `/app/models/auraface-v1/`, and verify SHA-256 checksums:
  ```bash
  sha256sum /app/models/auraface-v1/glintr100.onnx /app/models/auraface-v1/face_landmarker.task
  ```
  - **Docker Image Inclusion (local/CI builds):** Place the 3 files in `face-recognition-service/models/auraface-v1/` before running `docker build`; `Dockerfile` copies `models` into `/app/models`.
- **Probes:**
  - `GET /health`: service liveness (`200 OK`, reports `modelLoaded`, `modelExists`, `modelReadable`, `detectorExists`, `detectorReadable`, `detectorType`, `sha256Verified`, `licenseVerified`)
  - `GET /ready`: strict readiness (`200 OK` when both MediaPipe detector & AuraFace ONNX are loaded; `503` otherwise)

---

## Local Setup & Testing

```bash
cd face-recognition-service
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m pytest -q
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
