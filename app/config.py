import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    environment: str = 'development'
    port: int = 8000
    recognition_api_key: str = ''

    # Lightweight InsightFace buffalo_sc ONNX configuration (fits comfortably within 512 MiB container RAM)
    insightface_model_name: str = 'buffalo_sc'
    insightface_model_version: str = '1.0'
    insightface_model_root: str = './models'
    insightface_det_size: int = 320

    # Never auto-download weights unless explicitly opted in by the deployer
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
