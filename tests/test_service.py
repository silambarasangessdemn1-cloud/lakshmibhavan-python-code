import base64
import unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.recognizer import match_probe_against_candidates, normalize_l2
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


if __name__ == '__main__':
    unittest.main()
