from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    environment: str = 'development'
    port: int = 8000
    recognition_api_key: str = ''

    # Direct filesystem directory containing AuraFace-v1 ONNX weights & LICENSE.md
    # Locally: ./models/auraface-v1  |  Render Persistent Disk: /var/data/models/auraface-v1
    model_path: str = './models/auraface-v1'
    insightface_model_name: str = 'auraface-v1'
    insightface_model_version: str = '1.0'
    insightface_det_size: int = 640
    expected_embedding_dim: int = 512
    require_commercial_license: bool = True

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
