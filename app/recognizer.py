import base64
import binascii
import gc
import logging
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

logger = logging.getLogger('face-recognition-service')

REQUIRED_AURAFACE_FILES = ('scrfd_10g_bnkps.onnx', 'glintr100.onnx')
RESTRICTED_INSIGHTFACE_PACKS = frozenset(
    {'buffalo_l', 'buffalo_m', 'buffalo_s', 'buffalo_sc', 'antelopev2'}
)
RESTRICTED_PACK_FILENAMES = frozenset(
    {'w600k_r50.onnx', 'w600k_mbf.onnx', 'det_10g.onnx', 'det_500m.onnx'}
)


class _AuraFacePipeline:
    """Direct single-directory detector + recognizer pipeline bypassing FaceAnalysis root/models nesting."""

    def __init__(self, det_model, rec_model):
        self.det_model = det_model
        self.rec_model = rec_model

    def get(self, img: np.ndarray, max_num: int = 0) -> List[object]:
        from insightface.app.common import Face

        bboxes, kpss = self.det_model.detect(img, max_num=max_num, metric='default')
        if bboxes is None or bboxes.shape[0] == 0:
            return []

        faces: List[object] = []
        for i in range(bboxes.shape[0]):
            bbox = bboxes[i, 0:4]
            det_score = float(bboxes[i, 4])
            kps = kpss[i] if kpss is not None else None
            face = Face(bbox=bbox, kps=kps, det_score=det_score)
            self.rec_model.get(img, face)
            faces.append(face)
        return faces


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
    Wraps AuraFace-v1 ONNX detection and recognition loading directly from MODEL_PATH.
    Loaded once at service startup; enforces commercial license verification and schema validation.
    Never downloads weights automatically and never falls back to buffalo_l/buffalo_s.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_loaded = False
        self.load_error: Optional[str] = None
        self.resolved_model_path = os.path.abspath(settings.model_path)
        self.embedding_dim: Optional[int] = None
        self.license_verified = False
        self.license_summary: str = 'unverified'
        self.app = None

    @staticmethod
    def _validate_onnx_models(
        det_path: str,
        rec_path: str,
        expected_embedding_dim: int,
        ort_opts,
    ) -> int:
        import onnxruntime as ort

        det_sess = ort.InferenceSession(
            det_path,
            sess_options=ort_opts,
            providers=['CPUExecutionProvider'],
        )
        det_inputs = det_sess.get_inputs()
        det_outputs = det_sess.get_outputs()
        if len(det_inputs) != 1 or len(det_inputs[0].shape) != 4:
            raise ValueError(
                f'Invalid detection ONNX input structure in {os.path.basename(det_path)}: '
                f'{[(i.name, i.shape) for i in det_inputs]}'
            )
        if det_inputs[0].shape[1] not in (3, None, 'None') and not isinstance(det_inputs[0].shape[1], str):
            raise ValueError(
                f'Unexpected detection channel count in {os.path.basename(det_path)}: {det_inputs[0].shape}'
            )
        if len(det_outputs) < 6:
            raise ValueError(
                f'Invalid SCRFD detection output count in {os.path.basename(det_path)}: '
                f'expected >= 6, found {len(det_outputs)}'
            )
        del det_sess

        rec_sess = ort.InferenceSession(
            rec_path,
            sess_options=ort_opts,
            providers=['CPUExecutionProvider'],
        )
        rec_inputs = rec_sess.get_inputs()
        rec_outputs = rec_sess.get_outputs()
        if len(rec_inputs) != 1 or len(rec_inputs[0].shape) != 4:
            raise ValueError(
                f'Invalid recognition ONNX input structure in {os.path.basename(rec_path)}: '
                f'{[(i.name, i.shape) for i in rec_inputs]}'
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
                f'Invalid recognition ONNX output structure in {os.path.basename(rec_path)}: '
                f'{[(o.name, o.shape) for o in rec_outputs]}'
            )

        dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
        out = rec_sess.run([rec_outputs[0].name], {rec_inputs[0].name: dummy})[0]
        if out.ndim != 2 or out.shape[1] != expected_embedding_dim:
            raise ValueError(
                f'Unexpected AuraFace embedding output shape {tuple(out.shape)}; '
                f'expected (1, {expected_embedding_dim})'
            )
        actual_dim = int(out.shape[1])
        del rec_sess
        return actual_dim

    def _verify_license_and_files(self, model_dir: str) -> Tuple[str, str]:
        model_name_norm = self.settings.insightface_model_name.strip().lower()
        if model_name_norm in RESTRICTED_INSIGHTFACE_PACKS:
            raise ValueError(
                f'Model "{self.settings.insightface_model_name}" is disallowed. '
                f'Non-commercial packs (buffalo_l/buffalo_s/antelopev2) are disabled; '
                f'use AuraFace-v1 (Apache-2.0) at MODEL_PATH.'
            )
        if self.settings.allow_pretrained_auto_download:
            raise ValueError(
                'ALLOW_PRETRAINED_AUTO_DOWNLOAD must remain false. '
                'Supply verified AuraFace-v1 ONNX files directly in MODEL_PATH.'
            )

        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f'MODEL_PATH directory does not exist: "{model_dir}". '
                f'Mount or place AuraFace-v1 files ({", ".join(REQUIRED_AURAFACE_FILES)}, LICENSE.md) '
                f'directly inside "{model_dir}".'
            )

        present_entries = set(os.listdir(model_dir))
        restricted_found = sorted(RESTRICTED_PACK_FILENAMES.intersection(present_entries))
        if restricted_found:
            raise ValueError(
                f'Restricted non-commercial InsightFace ONNX file(s) detected in "{model_dir}": '
                f'{restricted_found}. Only AuraFace-v1 weights are permitted.'
            )

        missing_files = [
            f for f in REQUIRED_AURAFACE_FILES
            if not os.path.isfile(os.path.join(model_dir, f))
            or os.path.getsize(os.path.join(model_dir, f)) == 0
        ]
        if missing_files:
            raise FileNotFoundError(
                f'Missing required AuraFace ONNX file(s) in MODEL_PATH "{model_dir}": {missing_files}. '
                f'Expected files directly in "{model_dir}": {", ".join(REQUIRED_AURAFACE_FILES)}.'
            )

        license_path = os.path.join(model_dir, 'LICENSE.md')
        if os.path.isfile(license_path):
            with open(license_path, 'r', encoding='utf-8', errors='ignore') as lf:
                license_text = lf.read(16384)
            if 'Apache License' in license_text and '2.0' in license_text:
                self.license_verified = True
                self.license_summary = 'Apache-2.0 (LICENSE.md verified)'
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
                f'Include Apache-2.0 LICENSE.md from fal/AuraFace-v1 alongside the ONNX weights.'
            )
        else:
            self.license_verified = False
            self.license_summary = 'license-check-disabled'

        return (
            os.path.join(model_dir, 'scrfd_10g_bnkps.onnx'),
            os.path.join(model_dir, 'glintr100.onnx'),
        )

    def startup_load(self) -> None:
        model_dir = os.path.abspath(self.settings.model_path)
        self.resolved_model_path = model_dir
        self.model_loaded = False
        self.license_verified = False
        self.embedding_dim = None
        self.app = None

        try:
            det_path, rec_path = self._verify_license_and_files(model_dir)

            import onnxruntime as ort
            from insightface import model_zoo

            ort.set_default_logger_severity(3)
            ort_opts = ort.SessionOptions()
            ort_opts.intra_op_num_threads = 1
            ort_opts.inter_op_num_threads = 1
            ort_opts.enable_cpu_mem_arena = False
            ort_opts.enable_mem_pattern = False

            actual_dim = self._validate_onnx_models(
                det_path=det_path,
                rec_path=rec_path,
                expected_embedding_dim=self.settings.expected_embedding_dim,
                ort_opts=ort_opts,
            )

            det_model = model_zoo.get_model(
                det_path,
                sess_options=ort_opts,
                providers=['CPUExecutionProvider'],
            )
            rec_model = model_zoo.get_model(
                rec_path,
                sess_options=ort_opts,
                providers=['CPUExecutionProvider'],
            )
            if det_model is None or rec_model is None:
                raise RuntimeError('InsightFace model_zoo.get_model returned None for AuraFace ONNX.')
            if getattr(det_model, 'taskname', '') != 'detection':
                raise ValueError(
                    f'Expected scrfd_10g_bnkps.onnx taskname="detection", got "{getattr(det_model, "taskname", "")}"'
                )
            if getattr(rec_model, 'taskname', '') != 'recognition':
                raise ValueError(
                    f'Expected glintr100.onnx taskname="recognition", got "{getattr(rec_model, "taskname", "")}"'
                )

            det_model.prepare(
                ctx_id=-1,
                input_size=(self.settings.insightface_det_size, self.settings.insightface_det_size),
                det_thresh=0.5,
            )
            rec_model.prepare(ctx_id=-1)
            gc.collect()

            self.app = _AuraFacePipeline(det_model=det_model, rec_model=rec_model)
            self.embedding_dim = actual_dim
            self.model_loaded = True
            self.load_error = None
        except Exception as exc:
            self.app = None
            self.model_loaded = False
            self.load_error = f'Failed to load AuraFace model from "{model_dir}": {exc}'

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
