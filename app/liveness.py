from typing import Tuple
import cv2
import numpy as np
from app.schemas import PassiveLivenessReport, QualityReport


def evaluate_face_quality(
    image_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    det_score: float,
    face_count: int,
    min_face_size_px: int,
    min_sharpness: float,
    min_brightness: float,
    max_brightness: float,
) -> QualityReport:
    """Evaluates face resolution, focus sharpness, and lighting exposure."""
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1_c, y1_c = max(0, x1), max(0, y1)
    x2_c, y2_c = min(w_img, x2), min(h_img, y2)

    face_w = max(0, x2_c - x1_c)
    face_h = max(0, y2_c - y1_c)

    if face_w < min_face_size_px or face_h < min_face_size_px:
        return QualityReport(
            faceCount=face_count,
            faceWidthPx=face_w,
            faceHeightPx=face_h,
            brightness=0.0,
            sharpness=0.0,
            detScore=float(det_score),
            passed=False,
            reason='MOVE_CLOSER_FACE_TOO_SMALL',
        )

    crop = image_bgr[y1_c:y2_c, x1_c:x2_c]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if brightness < min_brightness:
        return QualityReport(
            faceCount=face_count,
            faceWidthPx=face_w,
            faceHeightPx=face_h,
            brightness=round(brightness, 2),
            sharpness=round(sharpness, 2),
            detScore=float(det_score),
            passed=False,
            reason='INSUFFICIENT_LIGHTING',
        )

    if brightness > max_brightness:
        return QualityReport(
            faceCount=face_count,
            faceWidthPx=face_w,
            faceHeightPx=face_h,
            brightness=round(brightness, 2),
            sharpness=round(sharpness, 2),
            detScore=float(det_score),
            passed=False,
            reason='OVEREXPOSED_LIGHTING',
        )

    if sharpness < min_sharpness:
        return QualityReport(
            faceCount=face_count,
            faceWidthPx=face_w,
            faceHeightPx=face_h,
            brightness=round(brightness, 2),
            sharpness=round(sharpness, 2),
            detScore=float(det_score),
            passed=False,
            reason='BLURRY_FACE_IMAGE',
        )

    return QualityReport(
        faceCount=face_count,
        faceWidthPx=face_w,
        faceHeightPx=face_h,
        brightness=round(brightness, 2),
        sharpness=round(sharpness, 2),
        detScore=float(det_score),
        passed=True,
        reason=None,
    )


def evaluate_passive_liveness(
    image_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    min_score: float = 0.45,
) -> PassiveLivenessReport:
    """
    Heuristic passive presentation-attack check analyzing:
    1. 2D FFT high-frequency periodic energy (screen pixel grids / Moire patterns)
    2. YCrCb chrominance dispersion inside face ROI (washed-out printouts / flat masks)
    3. Highlight clipping ratio (glossy screen glare)
    Note: Heuristic passive check paired with frontend MediaPipe active liveness.
    """
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1_c, y1_c = max(0, x1), max(0, y1)
    x2_c, y2_c = min(w_img, x2), min(h_img, y2)

    crop = image_bgr[y1_c:y2_c, x1_c:x2_c]
    if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
        return PassiveLivenessReport(
            passed=False,
            score=0.0,
            moireArtifactRatio=1.0,
            skinColorSpread=0.0,
            reason='FACE_ROI_TOO_SMALL',
        )

    resized = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1. Frequency domain peak/Moire metric
    f = np.fft.fft2(gray - np.mean(gray))
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    total_energy = float(np.sum(magnitude) + 1e-6)
    center_r = 16
    mid = 64
    outer_mask = np.ones_like(magnitude, dtype=bool)
    outer_mask[mid - center_r : mid + center_r, mid - center_r : mid + center_r] = False
    outer_mag = magnitude[outer_mask]
    high_freq_peak = float(np.max(outer_mag) / (np.mean(outer_mag) + 1e-6))
    high_freq_energy_ratio = float(np.sum(outer_mag) / total_energy)

    # Periodic screen grid tends to produce sharp narrow outer FFT spikes
    moire_artifact_ratio = min(1.0, high_freq_peak / 90.0)

    # 2. YCrCb skin chrominance diversity
    ycrcb = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
    cr_std = float(np.std(ycrcb[:, :, 1]))
    cb_std = float(np.std(ycrcb[:, :, 2]))
    skin_color_spread = cr_std + cb_std

    # 3. Glare clipping ratio
    glare_ratio = float(np.mean(gray > 248))

    # Combine heuristic sub-scores into [0, 1]
    score = 1.0
    reason = None

    if moire_artifact_ratio > 0.72:
        score -= 0.45
        reason = 'SUSPECTED_SCREEN_MOIRE_ARTIFACT'
    elif high_freq_energy_ratio < 0.25:
        score -= 0.25

    if skin_color_spread < 6.0:
        score -= 0.45
        reason = reason or 'FLAT_LOW_CHROMINANCE_SURFACE'

    if glare_ratio > 0.22:
        score -= 0.25
        reason = reason or 'EXCESSIVE_SURFACE_GLARE'

    score = max(0.0, min(1.0, score))
    passed = score >= min_score and reason is None

    if not passed and reason is None:
        reason = 'PASSIVE_LIVENESS_SCORE_LOW'

    return PassiveLivenessReport(
        passed=passed,
        score=round(score, 4),
        moireArtifactRatio=round(moire_artifact_ratio, 4),
        skinColorSpread=round(skin_color_spread, 2),
        reason=reason,
    )
