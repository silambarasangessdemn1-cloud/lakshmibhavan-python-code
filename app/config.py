from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

# Verified official SHA-256 digests (fal/AuraFace-v1 glintr100.onnx + Google MediaPipe face_landmarker.task)
DEFAULT_AURAFACE_ONNX_SHA256 = 'a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60'
DEFAULT_MEDIAPIPE_TASK_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    environment: str = 'development'
    port: int = 8000
    recognition_api_key: str = ''

    # Single directory holding AuraFace glintr100.onnx, face_landmarker.task, and LICENSE.md
    # Local: ./models/auraface-v1  |  Render Persistent Disk: /var/data/models/auraface-v1
    model_path: str = './models/auraface-v1'
    # Optional override if face_landmarker.task lives outside MODEL_PATH (defaults to <MODEL_PATH>/face_landmarker.task)
    detector_model_path: Optional[str] = None

    insightface_model_name: str = 'auraface-v1'
    insightface_model_version: str = '1.0'
    expected_embedding_dim: int = 512
    min_detection_confidence: float = 0.5
    require_commercial_license: bool = True

    # SHA-256 verification digests (set empty string "" to disable check in custom fine-tunes)
    verify_model_sha256: bool = True
    auraface_onnx_sha256: str = DEFAULT_AURAFACE_ONNX_SHA256
    mediapipe_task_sha256: str = DEFAULT_MEDIAPIPE_TASK_SHA256

    # Never download weights automatically
    allow_pretrained_auto_download: bool = False

    # Cosine similarity threshold & separation margin (calibrated on L2-normalized 512-D embeddings)
    recognition_threshold: float = 0.42
    ambiguity_margin: float = 0.06
    multi_sample_floor_offset: float = 0.12

    # Image & quality limits
    max_image_size: int = 5 * 1024 * 1024
    min_face_size_px: int = 72
    min_sharpness_laplacian: float = 30.0
    min_brightness: float = 40.0
    max_brightness: float = 245.0

    # Passive PAD thresholds
    min_passive_liveness_score: float = 0.45

    # Concurrency limit
    max_concurrent_inferences: int = 4

    # Internal CORS (service must stay private behind Node.js)
    allowed_origins: str = ''


@lru_cache()
def get_settings() -> Settings:
    return Settings()
