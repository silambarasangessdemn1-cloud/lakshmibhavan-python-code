import base64
import os
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient

from app.alignment import align_face_for_arcface, preprocess_arcface_input
from app.config import Settings
from app.detector import extract_five_point_landmarks
from app.main import app, recognizer
from app.recognizer import InsightFaceRecognizer, match_probe_against_candidates, normalize_l2
from app.schemas import CandidateEmbedding, PassiveLivenessReport, QualityReport


def make_unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    return normalize_l2(vec)


class RecognitionServiceTests(unittest.TestCase):
    def setUp(self):
        self.quality_ok = QualityReport(
            faceCount=1,
            faceWidthPx=180,
            faceHeightPx=200,
            brightness=130.0,
            sharpness=95.0,
            detScore=0.92,
            passed=True,
        )
        self.live_ok = PassiveLivenessReport(
            passed=True,
            score=0.9,
            moireArtifactRatio=0.1,
            skinColorSpread=22.0,
        )

    def test_valid_match_and_threshold(self):
        emp_a_1 = make_unit_vec(1)
        emp_a_2 = normalize_l2(emp_a_1 + 0.05 * make_unit_vec(2))
        emp_b = make_unit_vec(99)

        probe = normalize_l2(0.85 * emp_a_1 + 0.15 * emp_a_2)
        cands = [
            CandidateEmbedding(employeeId='EMP-A', embeddings=[emp_a_1.tolist(), emp_a_2.tolist()]),
            CandidateEmbedding(employeeId='EMP-B', embeddings=[emp_b.tolist()]),
        ]
        res = match_probe_against_candidates(
            probe=probe,
            candidates=cands,
            threshold=0.42,
            ambiguity_margin=0.06,
            multi_sample_floor_offset=0.12,
            model_name='auraface-v1',
            model_version='1.0',
            quality=self.quality_ok,
            liveness=self.live_ok,
        )
        self.assertTrue(res.matched)
        self.assertEqual(res.employeeId, 'EMP-A')
        self.assertGreaterEqual(res.similarity, 0.9)
        self.assertEqual(res.rejectionReason, 'NONE')

    def test_unregistered_rejection(self):
        cands = [
            CandidateEmbedding(employeeId='EMP-A', embeddings=[make_unit_vec(10).tolist()]),
        ]
        stranger = make_unit_vec(404)
        res = match_probe_against_candidates(
            probe=stranger,
            candidates=cands,
            threshold=0.42,
            ambiguity_margin=0.06,
            multi_sample_floor_offset=0.12,
            model_name='auraface-v1',
            model_version='1.0',
            quality=self.quality_ok,
            liveness=self.live_ok,
        )
        self.assertFalse(res.matched)
        self.assertIsNone(res.employeeId)
        self.assertEqual(res.rejectionReason, 'SIMILARITY_BELOW_THRESHOLD')

    def test_ambiguous_candidates_rejected(self):
        base = make_unit_vec(7)
        twin = normalize_l2(base + 0.04 * make_unit_vec(8))
        cands = [
            CandidateEmbedding(employeeId='EMP-1', embeddings=[base.tolist()]),
            CandidateEmbedding(employeeId='EMP-2', embeddings=[twin.tolist()]),
        ]
        res = match_probe_against_candidates(
            probe=base,
            candidates=cands,
            threshold=0.42,
            ambiguity_margin=0.06,
            multi_sample_floor_offset=0.12,
            model_name='auraface-v1',
            model_version='1.0',
            quality=self.quality_ok,
            liveness=self.live_ok,
        )
        self.assertFalse(res.matched)
        self.assertEqual(res.rejectionReason, 'AMBIGUOUS_CANDIDATE_MARGIN')

    def test_rejects_incompatible_128d_legacy_vectors(self):
        legacy_128 = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
        cands = [CandidateEmbedding(employeeId='LEGACY', embeddings=[legacy_128.tolist()])]
        res = match_probe_against_candidates(
            probe=make_unit_vec(5, dim=512),
            candidates=cands,
            threshold=0.42,
            ambiguity_margin=0.06,
            multi_sample_floor_offset=0.12,
            model_name='auraface-v1',
            model_version='1.0',
            quality=self.quality_ok,
            liveness=self.live_ok,
        )
        self.assertFalse(res.matched)
        self.assertEqual(res.rejectionReason, 'NO_COMPATIBLE_ENROLLED_TEMPLATES')

    def test_health_and_api_key_protection(self):
        client = TestClient(app)
        h = client.get('/health')
        self.assertEqual(h.status_code, 200)
        payload_b64 = base64.b64encode(b'not-an-image').decode('ascii')
        with patch('app.main.settings.recognition_api_key', 'secret-key'):
            r = client.post(
                '/api/v1/recognize',
                json={
                    'imageBase64': payload_b64 * 4,
                    'candidates': [{'employeeId': 'E1', 'embeddings': [make_unit_vec(1).tolist()]}],
                },
                headers={'X-API-Key': 'wrong'},
            )
            self.assertEqual(r.status_code, 401)

    def test_health_ready_and_503_when_model_unloaded(self):
        client = TestClient(app)
        with patch.object(recognizer, 'model_loaded', False), patch.object(
            recognizer, 'load_error', 'Missing weights'
        ), patch.object(recognizer, 'model_file_exists', False), patch.object(
            recognizer, 'model_file_readable', False
        ):
            h = client.get('/health')
            self.assertEqual(h.status_code, 200)
            self.assertFalse(h.json()['modelLoaded'])
            self.assertFalse(h.json()['modelExists'])
            self.assertFalse(h.json()['modelReadable'])

            ready_res = client.get('/ready')
            self.assertEqual(ready_res.status_code, 503)
            self.assertFalse(ready_res.json()['ready'])

            payload_b64 = base64.b64encode(b'not-an-image' * 4).decode('ascii')
            with patch('app.main.settings.recognition_api_key', ''):
                enr = client.post(
                    '/api/v1/enroll',
                    json={'employeeId': 'E1', 'imageBase64': payload_b64},
                )
                self.assertEqual(enr.status_code, 503)

                rec = client.post(
                    '/api/v1/recognize',
                    json={
                        'imageBase64': payload_b64,
                        'candidates': [{'employeeId': 'E1', 'embeddings': [make_unit_vec(1).tolist()]}],
                    },
                )
                self.assertEqual(rec.status_code, 503)

        with patch.object(recognizer, 'model_loaded', True), patch.object(
            recognizer, 'embedding_dim', 512
        ), patch.object(recognizer, 'license_verified', True), patch.object(
            recognizer, 'load_error', None
        ):
            ready_ok = client.get('/ready')
            self.assertEqual(ready_ok.status_code, 200)
            self.assertTrue(ready_ok.json()['ready'])

    def test_model_path_and_license_guards(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Missing directory reports only single MODEL_PATH
            missing_dir = os.path.join(tmpdir, 'auraface-v1')
            r1 = InsightFaceRecognizer(Settings(model_path=missing_dir))
            r1.startup_load()
            self.assertFalse(r1.model_loaded)
            self.assertIn(os.path.abspath(missing_dir), r1.load_error or '')
            self.assertNotIn('/models/models/', r1.load_error or '')

            # Rejects buffalo_s / buffalo_l pack fallback
            r2 = InsightFaceRecognizer(Settings(model_path=missing_dir, insightface_model_name='buffalo_s'))
            r2.startup_load()
            self.assertFalse(r2.model_loaded)
            self.assertIn('disallowed', (r2.load_error or '').lower())

            # Rejects missing Apache-2.0 LICENSE.md (without requiring scrfd_10g_bnkps.onnx)
            os.makedirs(missing_dir, exist_ok=True)
            for fname in ('glintr100.onnx', 'face_landmarker.task'):
                with open(os.path.join(missing_dir, fname), 'wb') as f:
                    f.write(b'placeholder')
            r3 = InsightFaceRecognizer(Settings(model_path=missing_dir))
            r3.startup_load()
            self.assertFalse(r3.model_loaded)
            self.assertIn('LICENSE.md', r3.load_error or '')
            self.assertNotIn('scrfd_10g_bnkps.onnx', r3.load_error or '')

            # Rejects SHA-256 mismatch when commercial LICENSE.md is present
            with open(os.path.join(missing_dir, 'LICENSE.md'), 'w', encoding='utf-8') as f:
                f.write('Apache License\nVersion 2.0')
            r4 = InsightFaceRecognizer(Settings(model_path=missing_dir))
            r4.startup_load()
            self.assertFalse(r4.model_loaded)
            self.assertIn('SHA-256 mismatch', r4.load_error or '')

    def test_five_point_alignment_and_arcface_preprocessing(self):
        class _Pt:
            def __init__(self, x, y, presence=0.95):
                self.x = x
                self.y = y
                self.presence = presence

        # Build synthetic 478 normalized landmarks matching a centered 200x200 face inside 400x400 image
        lms = [_Pt(0.5, 0.5) for _ in range(478)]
        lms[10] = _Pt(0.5, 0.25)   # forehead top
        lms[152] = _Pt(0.5, 0.75)  # chin bottom
        lms[234] = _Pt(0.25, 0.5)  # left cheek
        lms[454] = _Pt(0.75, 0.5)  # right cheek
        lms[468] = _Pt(0.41, 0.43)  # viewer-left eye center
        lms[473] = _Pt(0.59, 0.43)  # viewer-right eye center
        lms[1] = _Pt(0.50, 0.53)    # nose tip
        lms[61] = _Pt(0.43, 0.63)   # viewer-left mouth corner
        lms[291] = _Pt(0.57, 0.63)  # viewer-right mouth corner

        bbox, kps, det_score = extract_five_point_landmarks(lms, image_width=400, image_height=400)
        self.assertEqual(bbox, (100, 100, 300, 300))
        self.assertEqual(kps.shape, (5, 2))
        self.assertGreaterEqual(det_score, 0.9)

        dummy_bgr = np.full((400, 400, 3), 255, dtype=np.uint8)
        aligned_bgr, matrix = align_face_for_arcface(dummy_bgr, kps)
        self.assertEqual(aligned_bgr.shape, (112, 112, 3))
        self.assertEqual(matrix.shape, (2, 3))

        tensor = preprocess_arcface_input(aligned_bgr)
        self.assertEqual(tensor.shape, (1, 3, 112, 112))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(float(tensor.max()), 1.0, places=3)


if __name__ == '__main__':
    unittest.main()
