from typing import Tuple
import cv2
import numpy as np

# Canonical 112x112 ArcFace / AuraFace 5-point reference template:
# [viewer-left eye center, viewer-right eye center, nose tip, viewer-left mouth corner, viewer-right mouth corner]
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_face_for_arcface(
    image_bgr: np.ndarray,
    landmarks_5pt: np.ndarray,
    output_size: Tuple[int, int] = (112, 112),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes a 2D similarity transform from 5 facial landmarks onto the canonical
    ArcFace 112x112 reference coordinates and warps the BGR face crop.
    """
    pts = np.asarray(landmarks_5pt, dtype=np.float32)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        raise ValueError(f'Expected finite (5, 2) facial landmarks for ArcFace alignment, got {pts.shape}')

    dst = ARCFACE_DST_112.copy()
    if output_size != (112, 112):
        dst[:, 0] *= float(output_size[0]) / 112.0
        dst[:, 1] *= float(output_size[1]) / 112.0

    matrix, _ = cv2.estimateAffinePartial2D(pts, dst, method=cv2.LMEDS)
    if matrix is None or matrix.shape != (2, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError('Failed to estimate affine similarity matrix for face alignment')

    aligned_bgr = cv2.warpAffine(
        image_bgr,
        matrix,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return aligned_bgr, matrix


def preprocess_arcface_input(aligned_bgr: np.ndarray) -> np.ndarray:
    """
    Converts an aligned 112x112 BGR crop into AuraFace/ArcFace NCHW float32 input:
    RGB order, normalized via (pixel - 127.5) / 127.5 -> [-1, 1].
    """
    if aligned_bgr.shape[:2] != (112, 112):
        raise ValueError(f'Aligned face crop must be 112x112, got {aligned_bgr.shape[:2]}')

    blob = cv2.dnn.blobFromImage(
        aligned_bgr,
        scalefactor=1.0 / 127.5,
        size=(112, 112),
        mean=(127.5, 127.5, 127.5),
        swapRB=True,
    )
    return np.ascontiguousarray(blob, dtype=np.float32)
