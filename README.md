# Private InsightFace / AuraFace Recognition Microservice

This Python 3 FastAPI service performs server-side face detection, passive texture/frequency PAD checks, L2-normalized embedding extraction, and cosine similarity candidate matching for Shree Lakshmi Bhavan Attendance Manager.

> **Important Security Rule:** Keep this service on a private internal network behind the Node.js backend (`X-API-Key` header required). Never expose `/api/v1/enroll` or `/api/v1/recognize` directly to browsers.

## Model Licensing & Placement (Commercial Safety)

- The `insightface` Python package is MIT-licensed, while default downloadable packs (`buffalo_l`, `antelopev2`) are restricted to **non-commercial research** unless licensed separately.
- `ALLOW_PRETRAINED_AUTO_DOWNLOAD=false` is enforced by default so no restricted weights are downloaded automatically.
- For commercial deployments, download **AuraFace-v1 (Apache-2.0)** ONNX weights (e.g., `fal/AuraFace-v1` + Apache-2.0 detector ONNX) and place them inside:
  ```
  face-recognition-service/models/models/auraface-v1/*.onnx
  ```

## Local Setup (Python 3.10–3.12 recommended)

```bash
cd face-recognition-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

## Health Check & Tests

```bash
curl http://127.0.0.1:8000/health
pytest -q
```
