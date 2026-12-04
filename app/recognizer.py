import base64
import binascii
import gc
import os
from typing import List, Optional, Tuple
import cv2
import numpy as np

from app.config import Settings
from app.liveness import evaluate_face_quality, evaluate_passive_liveness
from app.schemas import (
    CandidateEmbedding,
    EnrollResponse,
    PassiveLivenessReport,
    QualityReport,
    RecognizeRequest,
    RecognizeResponse,
)


def decode_base64_image(image_b64: str, max_bytes: int) -> np.ndarray:
    """Validates and decodes a base64 or data-URI JPEG/PNG/WEBP image safely."""
    raw_b64 = image_b64.strip()
    if raw_b64.startswith('data:'):
        comma_idx = raw_b64.find(',')
        if comma_idx == -1:
            raise ValueError('Invalid data URL format')
        raw_b64 = raw_b64[comma_idx + 1 :]

    # Quick upper-bound check before allocation
    if len(raw_b64) > (max_bytes * 4) // 3 + 128:
        raise ValueError('Image exceeds maximum allowed size')

    try:
        img_bytes = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError('Invalid base64 image payload') from exc

    if len(img_bytes) == 0 or len(img_bytes) > max_bytes:
        raise ValueError('Image payload size out of allowed range')

    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Unable to decode image bytes')

    h, w = image.shape[:2]
    if w < 120 or h < 120 or w > 4096 or h > 4096:
        raise ValueError(f'Image dimensions {w}x{h} outside allowed range (120..4096)')

    # Cap working frame resolution to bound RAM spikes on 512 MiB containers
    max_dim = 640
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        image = cv2.resize(
            image,
            (max(120, int(round(w * scale))), max(120, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    return image


def normalize_l2(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError('Extracted embedding has zero or non-finite norm')
    normed = vec.astype(np.float32) / norm
    if not np.all(np.isfinite(normed)):
        raise ValueError('Embedding contains non-finite values')
    return normed


class InsightFaceRecognizer:
    """
    Wraps InsightFace model loading and inference.
    Loaded once at service startup; supports commercially permissive AuraFace-v1 ONNX weights.
    Never downloads restricted pretrained weights unless explicitly allowed by configuration.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_loaded = False
        self.load_error: Optional[str] = None
        self.app = None

    def startup_load(self) -> None:
        model_root = os.path.abspath(self.settings.insightface_model_root)
        model_name = self.settings.insightface_model_name
        candidate_dirs = [
            os.path.join(model_root, 'models', model_name),
            os.path.join(model_root, model_name),
        ]
        found_dir = next(
            (
                d
                for d in candidate_dirs
                if os.path.isdir(d) and any(f.endswith('.onnx') for f in os.listdir(d))
            ),
            None,
        )

        if not found_dir and not self.settings.allow_pretrained_auto_download:
            self.model_loaded = False
            self.load_error = (
                f'Model weights for "{model_name}" not found in {candidate_dirs}. '
                f'Place commercially licensed ONNX model files (e.g. AuraFace-v1 Apache-2.0) '
                f'into {candidate_dirs[0]} before serving live recognition.'
            )
            return

        try:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis

            ort.set_default_logger_severity(3)
            low_mem_opts = ort.SessionOptions()
            low_mem_opts.intra_op_num_threads = 1
            low_mem_opts.inter_op_num_threads = 1
            low_mem_opts.enable_cpu_mem_arena = False
            low_mem_opts.enable_mem_pattern = False
            low_mem_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

            orig_session = ort.InferenceSession

            def _low_mem_session(*args, **kwargs):
                if 'sess_options' not in kwargs or kwargs['sess_options'] is None:
                    kwargs['sess_options'] = low_mem_opts
                return orig_session(*args, **kwargs)

            ort.InferenceSession = _low_mem_session
            try:
                # InsightFace looks under <root>/models/<name>
                os.makedirs(os.path.join(model_root, 'models'), exist_ok=True)
                app = FaceAnalysis(
                    name=model_name,
                    root=model_root,
                    allowed_modules=['detection', 'recognition'],
                    providers=['CPUExecutionProvider'],
                )
                app.prepare(
                    ctx_id=-1,
                    det_size=(self.settings.insightface_det_size, self.settings.insightface_det_size),
                    det_thresh=0.5,
                )
            finally:
                ort.InferenceSession = orig_session
                gc.collect()

            self.app = app
            self.model_loaded = True
            self.load_error = None
        except Exception as exc:
            self.model_loaded = False
            self.load_error = f'Failed to initialize InsightFace model "{model_name}": {exc}'

    def _detect_single_face(self, image_bgr: np.ndarray) -> Tuple[Optional[object], QualityReport, PassiveLivenessReport]:
        if not self.model_loaded or self.app is None:
            raise RuntimeError(self.load_error or 'Face recognition model is not loaded')

        faces = self.app.get(image_bgr)
        face_count = len(faces) if faces else 0

        if face_count == 0:
            return (
                None,
                QualityReport(
                    faceCount=0,
                    faceWidthPx=0,
                    faceHeightPx=0,
                    brightness=0.0,
                    sharpness=0.0,
                    detScore=0.0,
                    passed=False,
                    reason='NO_FACE_DETECTED',
                ),
                PassiveLivenessReport(
                    passed=False,
                    score=0.0,
                    moireArtifactRatio=0.0,
                    skinColorSpread=0.0,
                    reason='NO_FACE_DETECTED',
                ),
            )

        if face_count > 1:
            return (
                None,
                QualityReport(
                    faceCount=face_count,
                    faceWidthPx=0,
                    faceHeightPx=0,
                    brightness=0.0,
                    sharpness=0.0,
                    detScore=0.0,
                    passed=False,
                    reason='MULTIPLE_FACES_DETECTED',
                ),
                PassiveLivenessReport(
                    passed=False,
                    score=0.0,
                    moireArtifactRatio=0.0,
                    skinColorSpread=0.0,
                    reason='MULTIPLE_FACES_DETECTED',
                ),
            )

        face = faces[0]
        box_raw = face.bbox.astype(int).tolist()
        bbox = (int(box_raw[0]), int(box_raw[1]), int(box_raw[2]), int(box_raw[3]))
        det_score = float(getattr(face, 'det_score', 1.0))

        quality = evaluate_face_quality(
            image_bgr=image_bgr,
            bbox=bbox,
            det_score=det_score,
            face_count=1,
            min_face_size_px=self.settings.min_face_size_px,
            min_sharpness=self.settings.min_sharpness_laplacian,
            min_brightness=self.settings.min_brightness,
            max_brightness=self.settings.max_brightness,
        )
        liveness = evaluate_passive_liveness(
            image_bgr=image_bgr,
            bbox=bbox,
            min_score=self.settings.min_passive_liveness_score,
        )
        return face, quality, liveness

    def enroll(self, employee_id: str, image_b64: str) -> EnrollResponse:
        image_bgr = decode_base64_image(image_b64, self.settings.max_image_size)
        face, quality, liveness = self._detect_single_face(image_bgr)

        if face is None:
            raise ValueError(quality.reason or 'Face detection failed during enrollment')
        if not quality.passed:
            raise ValueError(quality.reason or 'Face image failed quality checks')
        if not liveness.passed:
            raise ValueError(liveness.reason or 'Presentation-attack check rejected image')

        raw_emb = getattr(face, 'normed_embedding', None)
        if raw_emb is None:
            raw_emb = getattr(face, 'embedding', None)
        if raw_emb is None:
            raise ValueError('Model did not produce a face embedding')

        embedding = normalize_l2(np.asarray(raw_emb, dtype=np.float32))
        emb_list = [round(float(x), 6) for x in embedding.tolist()]

        return EnrollResponse(
            success=True,
            employeeId=employee_id,
            embedding=emb_list,
            embeddingDim=len(emb_list),
            modelName=self.settings.insightface_model_name,
            modelVersion=self.settings.insightface_model_version,
            quality=quality,
            liveness=liveness,
        )

    def recognize(self, req: RecognizeRequest) -> RecognizeResponse:
        threshold = (
            req.threshold if req.threshold is not None else self.settings.recognition_threshold
        )
        image_bgr = decode_base64_image(req.imageBase64, self.settings.max_image_size)
        face, quality, liveness = self._detect_single_face(image_bgr)

        if face is None:
            return RecognizeResponse(
                matched=False,
                thresholdUsed=threshold,
                rejectionReason=quality.reason or 'NO_FACE_DETECTED',
                modelName=self.settings.insightface_model_name,
                modelVersion=self.settings.insightface_model_version,
                quality=quality,
                liveness=liveness,
            )

        if not quality.passed:
            return RecognizeResponse(
                matched=False,
                thresholdUsed=threshold,
                rejectionReason=quality.reason or 'LOW_QUALITY_IMAGE',
                modelName=self.settings.insightface_model_name,
                modelVersion=self.settings.insightface_model_version,
                quality=quality,
                liveness=liveness,
            )

        if not liveness.passed:
            return RecognizeResponse(
                matched=False,
                thresholdUsed=threshold,
                rejectionReason=liveness.reason or 'LIVENESS_FAILED',
                modelName=self.settings.insightface_model_name,
                modelVersion=self.settings.insightface_model_version,
                quality=quality,
                liveness=liveness,
            )

        raw_emb = getattr(face, 'normed_embedding', None)
        if raw_emb is None:
            raw_emb = getattr(face, 'embedding', None)
        if raw_emb is None:
            return RecognizeResponse(
                matched=False,
                thresholdUsed=threshold,
                rejectionReason='EMBEDDING_EXTRACTION_FAILED',
                modelName=self.settings.insightface_model_name,
                modelVersion=self.settings.insightface_model_version,
                quality=quality,
                liveness=liveness,
            )

        probe = normalize_l2(np.asarray(raw_emb, dtype=np.float32))
        return match_probe_against_candidates(
            probe=probe,
            candidates=req.candidates,
            threshold=threshold,
            ambiguity_margin=self.settings.ambiguity_margin,
            multi_sample_floor_offset=self.settings.multi_sample_floor_offset,
            model_name=self.settings.insightface_model_name,
            model_version=self.settings.insightface_model_version,
            quality=quality,
            liveness=liveness,
        )


def match_probe_against_candidates(
    probe: np.ndarray,
    candidates: List[CandidateEmbedding],
    threshold: float,
    ambiguity_margin: float,
    multi_sample_floor_offset: float,
    model_name: str,
    model_version: str,
    quality: QualityReport,
    liveness: PassiveLivenessReport,
) -> RecognizeResponse:
    """
    Matches a L2-normalized probe embedding against authorized employee template vectors via cosine similarity.
    Separated as a pure helper so cosine ranking, ambiguity margins, and thresholds are unit-testable directly.
    """
    probe_norm = normalize_l2(probe)
    ranked = []

    for cand in candidates:
        valid_sims: List[float] = []
        for raw_vec in cand.embeddings:
            if len(raw_vec) != len(probe_norm):
                continue
            ref = np.asarray(raw_vec, dtype=np.float32)
            norm = float(np.linalg.norm(ref))
            if not np.isfinite(norm) or norm < 1e-6:
                continue
            sim = float(np.dot(probe_norm, ref / norm))
            valid_sims.append(sim)

        if not valid_sims:
            continue

        valid_sims.sort(reverse=True)
        best_sim = valid_sims[0]
        second_sample_sim = valid_sims[1] if len(valid_sims) > 1 else None
        ranked.append((best_sim, cand.employeeId, second_sample_sim, len(valid_sims)))

    if not ranked:
        return RecognizeResponse(
            matched=False,
            thresholdUsed=threshold,
            rejectionReason='NO_COMPATIBLE_ENROLLED_TEMPLATES',
            modelName=model_name,
            modelVersion=model_version,
            quality=quality,
            liveness=liveness,
        )

    ranked.sort(key=lambda x: x[0], reverse=True)
    best_sim, best_emp_id, best_second_sample, template_count = ranked[0]
    second_best_sim = ranked[1][0] if len(ranked) > 1 else None
    second_best_emp = ranked[1][1] if len(ranked) > 1 else None
    margin = (best_sim - second_best_sim) if second_best_sim is not None else None

    if best_sim < threshold:
        return RecognizeResponse(
            matched=False,
            similarity=round(best_sim, 4),
            secondBestEmployeeId=second_best_emp,
            secondBestSimilarity=round(second_best_sim, 4) if second_best_sim is not None else None,
            margin=round(margin, 4) if margin is not None else None,
            thresholdUsed=threshold,
            rejectionReason='SIMILARITY_BELOW_THRESHOLD',
            modelName=model_name,
            modelVersion=model_version,
            quality=quality,
            liveness=liveness,
        )

    if template_count >= 2 and best_second_sample is not None:
        if best_second_sample < (threshold - multi_sample_floor_offset):
            return RecognizeResponse(
                matched=False,
                similarity=round(best_sim, 4),
                secondBestEmployeeId=second_best_emp,
                secondBestSimilarity=round(second_best_sim, 4) if second_best_sim is not None else None,
                margin=round(margin, 4) if margin is not None else None,
                thresholdUsed=threshold,
                rejectionReason='MULTI_SAMPLE_CORROBORATION_FAILED',
                modelName=model_name,
                modelVersion=model_version,
                quality=quality,
                liveness=liveness,
            )

    if (
        second_best_sim is not None
        and second_best_sim >= (threshold - 0.05)
        and margin is not None
        and margin < ambiguity_margin
    ):
        return RecognizeResponse(
            matched=False,
            similarity=round(best_sim, 4),
            secondBestEmployeeId=second_best_emp,
            secondBestSimilarity=round(second_best_sim, 4),
            margin=round(margin, 4),
            thresholdUsed=threshold,
            rejectionReason='AMBIGUOUS_CANDIDATE_MARGIN',
            modelName=model_name,
            modelVersion=model_version,
            quality=quality,
            liveness=liveness,
        )

    return RecognizeResponse(
        matched=True,
        employeeId=best_emp_id,
        similarity=round(best_sim, 4),
        secondBestEmployeeId=second_best_emp,
        secondBestSimilarity=round(second_best_sim, 4) if second_best_sim is not None else None,
        margin=round(margin, 4) if margin is not None else None,
        thresholdUsed=threshold,
        rejectionReason='NONE',
        modelName=model_name,
        modelVersion=model_version,
        quality=quality,
        liveness=liveness,
    )
