from dataclasses import dataclass
import os
import threading
from typing import List, Tuple
import cv2
import numpy as np


@dataclass
class DetectedFace:
    bbox: Tuple[int, int, int, int]
    kps: np.ndarray  # (5, 2) float32: left_eye, right_eye, nose_tip, left_mouth, right_mouth
    det_score: float


def extract_five_point_landmarks(
    face_landmarks: list,
    image_width: int,
    image_height: int,
) -> Tuple[Tuple[int, int, int, int], np.ndarray, float]:
    """
    Maps MediaPipe FaceLandmarker 478/468 landmarks to:
      - Tight clamped pixel bbox (x1, y1, x2, y2)
      - 5-point ArcFace landmarks [(left_eye), (right_eye), (nose_tip), (left_mouth), (right_mouth)]
      - Mean landmark presence/visibility confidence score
    """
    if len(face_landmarks) < 468:
        raise ValueError(f'Expected >= 468 face landmarks from MediaPipe, got {len(face_landmarks)}')

    contour_pts = face_landmarks[:468]
    xs = [float(pt.x) * image_width for pt in contour_pts]
    ys = [float(pt.y) * image_height for pt in contour_pts]

    x1 = max(0, int(np.floor(min(xs))))
    y1 = max(0, int(np.floor(min(ys))))
    x2 = min(image_width, int(np.ceil(max(xs))))
    y2 = min(image_height, int(np.ceil(max(ys))))

    def pt_xy(idx: int) -> List[float]:
        lm = face_landmarks[idx]
        return [float(lm.x) * image_width, float(lm.y) * image_height]

    def mid_xy(i: int, j: int) -> List[float]:
        a = face_landmarks[i]
        b = face_landmarks[j]
        return [
            (float(a.x) + float(b.x)) * 0.5 * image_width,
            (float(a.y) + float(b.y)) * 0.5 * image_height,
        ]

    # MediaPipe FaceMesh indices:
    # 468 = subject right iris center (viewer-left in camera image), fallback [33, 133]
    # 473 = subject left iris center (viewer-right in camera image), fallback [362, 263]
    # 1 = nose tip; 61 = viewer-left mouth corner; 291 = viewer-right mouth corner
    has_iris = len(face_landmarks) > 473
    left_eye = pt_xy(468) if has_iris else mid_xy(33, 133)
    right_eye = pt_xy(473) if has_iris else mid_xy(362, 263)
    nose_tip = pt_xy(1)
    left_mouth = pt_xy(61)
    right_mouth = pt_xy(291)

    kps = np.array(
        [left_eye, right_eye, nose_tip, left_mouth, right_mouth],
        dtype=np.float32,
    )

    conf_vals = [
        float(getattr(face_landmarks[i], 'presence', 0.0) or 0.0)
        for i in (1, 33, 133, 263, 362, 61, 291)
    ]
    positive_confs = [c for c in conf_vals if c > 0.0]
    det_score = float(np.mean(positive_confs)) if positive_confs else 0.95

    return (x1, y1, x2, y2), kps, det_score


class MediaPipeFaceDetector:
    """
    Commercial-safe Apache-2.0 face detector + 5-point landmark extractor built on
    MediaPipe Tasks FaceLandmarker using a local .task bundle (never auto-downloads).
    """

    def __init__(self, task_model_path: str, min_confidence: float = 0.5, max_faces: int = 5):
        if not os.path.isfile(task_model_path) or os.path.getsize(task_model_path) == 0:
            raise FileNotFoundError(
                f'MediaPipe detector model not found at "{task_model_path}".'
            )

        os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self._lock = threading.Lock()
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task_model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def detect(self, image_bgr: np.ndarray) -> List[DetectedFace]:
        if image_bgr is None or image_bgr.size == 0:
            return []

        h, w = image_bgr.shape[:2]
        image_rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=image_rgb)

        with self._lock:
            result = self._landmarker.detect(mp_image)

        faces: List[DetectedFace] = []
        for lms in result.face_landmarks or []:
            bbox, kps, det_score = extract_five_point_landmarks(lms, w, h)
            faces.append(DetectedFace(bbox=bbox, kps=kps, det_score=det_score))
        return faces

    def close(self) -> None:
        with self._lock:
            if getattr(self, '_landmarker', None) is not None:
                self._landmarker.close()
                self._landmarker = None
