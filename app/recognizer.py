import base64
import binascii
import gc
import hashlib
import logging
import os
from typing import List, Optional, Tuple
import cv2
import numpy as np

from app.alignment import align_face_for_arcface, preprocess_arcface_input
from app.config import Settings
from app.detector import DetectedFace, MediaPipeFaceDetector
from app.liveness import evaluate_face_quality, evaluate_passive_liveness
from app.schemas import (
    CandidateEmbedding,
    EnrollResponse,
    PassiveLivenessReport,
    QualityReport,
    RecognizeRequest,
    RecognizeResponse,
)

logger = logging.getLogger('face-recognition-service')

REQUIRED_AURAFACE_RECOGNITION_FILE = 'glintr100.onnx'
REQUIRED_MEDIAPIPE_DETECTOR_FILE = 'face_landmarker.task'
RESTRICTED_INSIGHTFACE_PACKS = frozenset(
    {'buffalo_l', 'buffalo_m', 'buffalo_s', 'buffalo_sc', 'antelopev2'}
)
RESTRICTED_PACK_FILENAMES = frozenset(
    {'w600k_r50.onnx', 'w600k_mbf.onnx', 'det_10g.onnx', 'det_500m.onnx'}
)


def compute_file_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest().lower()


def decode_base64_image(image_b64: str, max_bytes: int) -> np.ndarray:
    """Validates and decodes a base64 or data-URI JPEG/PNG/WEBP image safely."""
    raw_b64 = image_b64.strip()
    if raw_b64.startswith('data:'):
        comma_idx = raw_b64.find(',')
        if comma_idx == -1:
            raise ValueError('Invalid data URL format')
        raw_b64 = raw_b64[comma_idx + 1 :]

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
    Decoupled Apache-2.0 recognition pipeline:
      1. Detection + 5-point landmarks via local MediaPipe FaceLandmarker (.task, Apache-2.0)
      2. Similarity face alignment + [-1, 1] RGB preprocessing (112x112)
      3. Embedding extraction via AuraFace-v1 glintr100.onnx (Apache-2.0) in ONNX Runtime

    Does not depend on scrfd_10g_bnkps.onnx or non-commercial InsightFace packs.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_loaded = False
        self.load_error: Optional[str] = None
        self.resolved_model_path = os.path.abspath(settings.model_path)
        self.resolved_detector_path = os.path.abspath(
            settings.detector_model_path
            or os.path.join(self.resolved_model_path, REQUIRED_MEDIAPIPE_DETECTOR_FILE)
        )
        self.embedding_dim: Optional[int] = None
        self.license_verified = False
        self.license_summary: str = 'unverified'
        self.sha256_verified = False
        self.model_file_exists = False
        self.model_file_readable = False
        self.detector_file_exists = False
        self.detector_file_readable = False
        self.missing_files: List[str] = []
        self.detector: Optional[MediaPipeFaceDetector] = None
        self.rec_session = None
        self.rec_input_name: Optional[str] = None
        self.rec_output_name: Optional[str] = None

    def _resolve_and_verify_files(self, model_dir: str, detector_path: str) -> Tuple[str, str]:
        model_name_norm = self.settings.insightface_model_name.strip().lower()
        if model_name_norm in RESTRICTED_INSIGHTFACE_PACKS:
            raise ValueError(
                f'Model "{self.settings.insightface_model_name}" is disallowed. '
                f'Non-commercial packs (buffalo_l/buffalo_s/antelopev2) are disabled; '
                f'use AuraFace-v1 (Apache-2.0) glintr100.onnx at MODEL_PATH.'
            )
        if self.settings.allow_pretrained_auto_download:
            raise ValueError(
                'ALLOW_PRETRAINED_AUTO_DOWNLOAD must remain false. '
                'Supply verified AuraFace-v1 and MediaPipe model files locally in MODEL_PATH.'
            )

        if not os.path.isdir(model_dir):
            self.missing_files = [
                REQUIRED_AURAFACE_RECOGNITION_FILE,
                REQUIRED_MEDIAPIPE_DETECTOR_FILE,
                'LICENSE.md',
            ]
            raise FileNotFoundError(
                f'MODEL_PATH directory does not exist: "{model_dir}". '
                f'Missing files {self.missing_files}.'
            )

        present_entries = set(os.listdir(model_dir))
        restricted_found = sorted(RESTRICTED_PACK_FILENAMES.intersection(present_entries))
        if restricted_found:
            raise ValueError(
                f'Restricted non-commercial InsightFace ONNX file(s) detected in "{model_dir}": '
                f'{restricted_found}. Only AuraFace-v1 glintr100.onnx is permitted.'
            )

        rec_path = os.path.join(model_dir, REQUIRED_AURAFACE_RECOGNITION_FILE)
        self.model_file_exists = os.path.isfile(rec_path)
        self.model_file_readable = self.model_file_exists and os.access(rec_path, os.R_OK)
        self.detector_file_exists = os.path.isfile(detector_path)
        self.detector_file_readable = self.detector_file_exists and os.access(detector_path, os.R_OK)

        missing: List[str] = []
        if not self.model_file_exists or os.path.getsize(rec_path) == 0:
            missing.append(REQUIRED_AURAFACE_RECOGNITION_FILE)
        if not self.detector_file_exists or os.path.getsize(detector_path) == 0:
            missing.append(REQUIRED_MEDIAPIPE_DETECTOR_FILE)
        license_path = os.path.join(model_dir, 'LICENSE.md')
        if self.settings.require_commercial_license and not os.path.isfile(license_path):
            missing.append('LICENSE.md')
        self.missing_files = missing

        if not self.model_file_exists or os.path.getsize(rec_path) == 0:
            raise FileNotFoundError(
                f'Missing required AuraFace recognition model "{REQUIRED_AURAFACE_RECOGNITION_FILE}" '
                f'in MODEL_PATH "{model_dir}". Missing files: {missing}.'
            )
        if not self.model_file_readable:
            raise PermissionError(
                f'AuraFace recognition model "{rec_path}" exists but is not readable.'
            )

        if not self.detector_file_exists or os.path.getsize(detector_path) == 0:
            raise FileNotFoundError(
                f'Missing MediaPipe FaceLandmarker model "{REQUIRED_MEDIAPIPE_DETECTOR_FILE}" at '
                f'"{detector_path}" (MODEL_PATH="{model_dir}"). Missing files: {missing}.'
            )
        if not self.detector_file_readable:
            raise PermissionError(
                f'MediaPipe detector model "{detector_path}" exists but is not readable.'
            )

        if os.path.isfile(license_path):
            with open(license_path, 'r', encoding='utf-8', errors='ignore') as lf:
                license_text = lf.read(16384)
            if 'Apache License' in license_text and '2.0' in license_text:
                self.license_verified = True
                self.license_summary = 'Apache-2.0 (AuraFace LICENSE.md + MediaPipe Apache-2.0)'
            elif self.settings.require_commercial_license:
                raise ValueError(
                    f'License check failed for "{license_path}": expected Apache License 2.0 text '
                    f'before commercial usage.'
                )
            else:
                self.license_verified = False
                self.license_summary = 'unverified-license-file'
        elif self.settings.require_commercial_license:
            raise FileNotFoundError(
                f'Commercial license verification failed: "LICENSE.md" not found in "{model_dir}". '
                f'Include Apache-2.0 LICENSE.md from fal/AuraFace-v1 alongside glintr100.onnx.'
            )
        else:
            self.license_verified = False
            self.license_summary = 'license-check-disabled'

        # Optional SHA-256 integrity checks
        sha_checks_passed = True
        if self.settings.verify_model_sha256:
            expected_onnx = self.settings.auraface_onnx_sha256.strip().lower()
            if expected_onnx:
                actual_onnx = compute_file_sha256(rec_path)
                if actual_onnx != expected_onnx:
                    raise ValueError(
                        f'SHA-256 mismatch for "{rec_path}": expected {expected_onnx}, got {actual_onnx}'
                    )
            else:
                sha_checks_passed = False

            expected_task = self.settings.mediapipe_task_sha256.strip().lower()
            if expected_task:
                actual_task = compute_file_sha256(detector_path)
                if actual_task != expected_task:
                    raise ValueError(
                        f'SHA-256 mismatch for "{detector_path}": expected {expected_task}, got {actual_task}'
                    )
            else:
                sha_checks_passed = False
        else:
            sha_checks_passed = False

        self.sha256_verified = sha_checks_passed
        return rec_path, detector_path

    @staticmethod
    def _load_and_validate_recognition_session(
        rec_path: str,
        expected_embedding_dim: int,
    ):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        ort_opts = ort.SessionOptions()
        ort_opts.intra_op_num_threads = 1
        ort_opts.inter_op_num_threads = 1
        ort_opts.enable_cpu_mem_arena = False
        ort_opts.enable_mem_pattern = False

        rec_sess = ort.InferenceSession(
            rec_path,
            sess_options=ort_opts,
            providers=['CPUExecutionProvider'],
        )
        rec_inputs = rec_sess.get_inputs()
        rec_outputs = rec_sess.get_outputs()
        if len(rec_inputs) != 1 or len(rec_inputs[0].shape) != 4:
            raise ValueError(
                f'Invalid AuraFace ONNX input structure in {os.path.basename(rec_path)}: '
                f'{[(i.name, i.shape) for i in rec_inputs]}'
            )
        if getattr(rec_inputs[0], 'type', 'tensor(float)') != 'tensor(float)':
            raise ValueError(
                f'AuraFace ONNX input type must be tensor(float), got {rec_inputs[0].type}'
            )

        in_shape = rec_inputs[0].shape
        if (in_shape[1] not in (3, None, 'None') and not isinstance(in_shape[1], str)) or (
            in_shape[2] not in (112, None, 'None') and not isinstance(in_shape[2], str)
        ) or (in_shape[3] not in (112, None, 'None') and not isinstance(in_shape[3], str)):
            raise ValueError(
                f'AuraFace recognition input must accept [N, 3, 112, 112], got {in_shape}'
            )

        if len(rec_outputs) != 1 or len(rec_outputs[0].shape) != 2:
            raise ValueError(
                f'Invalid AuraFace ONNX output structure in {os.path.basename(rec_path)}: '
                f'{[(o.name, o.shape) for o in rec_outputs]}'
            )
        if getattr(rec_outputs[0], 'type', 'tensor(float)') != 'tensor(float)':
            raise ValueError(
                f'AuraFace ONNX output type must be tensor(float), got {rec_outputs[0].type}'
            )

        in_name = rec_inputs[0].name
        out_name = rec_outputs[0].name
        probe_tensor = preprocess_arcface_input(np.full((112, 112, 3), 127, dtype=np.uint8))
        out = rec_sess.run([out_name], {in_name: probe_tensor})[0]
        if out.ndim != 2 or out.shape[1] != expected_embedding_dim:
            raise ValueError(
                f'Unexpected AuraFace embedding output shape {tuple(out.shape)}; '
                f'expected (1, {expected_embedding_dim})'
            )
        if not np.all(np.isfinite(out)) or float(np.linalg.norm(out[0])) < 1e-6:
            raise ValueError('AuraFace ONNX validation forward pass returned zero or non-finite embedding')
        return rec_sess, in_name, out_name, int(out.shape[1])

    def startup_load(self) -> None:
        model_dir = os.path.abspath(self.settings.model_path)
        detector_path = os.path.abspath(
            self.settings.detector_model_path
            or os.path.join(model_dir, REQUIRED_MEDIAPIPE_DETECTOR_FILE)
        )
        self.resolved_model_path = model_dir
        self.resolved_detector_path = detector_path

        if self.detector is not None:
            self.detector.close()
            self.detector = None
        self.rec_session = None
        self.rec_input_name = None
        self.rec_output_name = None
        self.model_loaded = False
        self.license_verified = False
        self.sha256_verified = False
        self.model_file_exists = False
        self.model_file_readable = False
        self.detector_file_exists = False
        self.detector_file_readable = False
        self.missing_files = []
        self.embedding_dim = None

        try:
            rec_path, verified_det_path = self._resolve_and_verify_files(model_dir, detector_path)

            detector = MediaPipeFaceDetector(
                task_model_path=verified_det_path,
                min_confidence=self.settings.min_detection_confidence,
                max_faces=5,
            )
            rec_sess, in_name, out_name, actual_dim = self._load_and_validate_recognition_session(
                rec_path=rec_path,
                expected_embedding_dim=self.settings.expected_embedding_dim,
            )
            gc.collect()

            self.detector = detector
            self.rec_session = rec_sess
            self.rec_input_name = in_name
            self.rec_output_name = out_name
            self.embedding_dim = actual_dim
            self.model_loaded = True
            self.load_error = None
        except Exception as exc:
            self.detector = None
            self.rec_session = None
            self.rec_input_name = None
            self.rec_output_name = None
            self.model_loaded = False
            self.load_error = f'Failed to load AuraFace + MediaPipe from "{model_dir}": {exc}'

    def _detect_single_face(
        self, image_bgr: np.ndarray
    ) -> Tuple[Optional[DetectedFace], QualityReport, PassiveLivenessReport]:
        if not self.model_loaded or self.detector is None or self.rec_session is None:
            raise RuntimeError(self.load_error or 'Face recognition model is not loaded')

        faces = self.detector.detect(image_bgr)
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
        quality = evaluate_face_quality(
            image_bgr=image_bgr,
            bbox=face.bbox,
            det_score=face.det_score,
            face_count=1,
            min_face_size_px=self.settings.min_face_size_px,
            min_sharpness=self.settings.min_sharpness_laplacian,
            min_brightness=self.settings.min_brightness,
            max_brightness=self.settings.max_brightness,
        )
        liveness = evaluate_passive_liveness(
            image_bgr=image_bgr,
            bbox=face.bbox,
            min_score=self.settings.min_passive_liveness_score,
        )
        return face, quality, liveness

    def extract_embedding(self, image_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        if not self.model_loaded or self.rec_session is None:
            raise RuntimeError(self.load_error or 'Face recognition model is not loaded')

        aligned_bgr, _ = align_face_for_arcface(image_bgr, face.kps, output_size=(112, 112))
        blob = preprocess_arcface_input(aligned_bgr)
        raw = self.rec_session.run([self.rec_output_name], {self.rec_input_name: blob})[0]
        if raw is None or raw.ndim != 2 or raw.shape[0] < 1:
            raise ValueError('AuraFace ONNX returned empty embedding output')
        return normalize_l2(np.asarray(raw[0], dtype=np.float32))

    def enroll(self, employee_id: str, image_b64: str) -> EnrollResponse:
        image_bgr = decode_base64_image(image_b64, self.settings.max_image_size)
        face, quality, liveness = self._detect_single_face(image_bgr)

        if face is None:
            raise ValueError(quality.reason or 'Face detection failed during enrollment')
        if not quality.passed:
            raise ValueError(quality.reason or 'Face image failed quality checks')
        if not liveness.passed:
            raise ValueError(liveness.reason or 'Presentation-attack check rejected image')

        embedding = self.extract_embedding(image_bgr, face)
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

        try:
            probe = self.extract_embedding(image_bgr, face)
        except Exception:
            return RecognizeResponse(
                matched=False,
                thresholdUsed=threshold,
                rejectionReason='EMBEDDING_EXTRACTION_FAILED',
                modelName=self.settings.insightface_model_name,
                modelVersion=self.settings.insightface_model_version,
                quality=quality,
                liveness=liveness,
            )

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
