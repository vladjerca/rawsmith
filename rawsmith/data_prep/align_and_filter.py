import cv2
import numpy as np

MIN_INLIERS = 100
MIN_INLIER_RATIO = 0.25
MIN_COVER = 0.995
MAX_ASPECT_DELTA = 0.01


def _equalized_gray(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)


def aspect_delta(raw_shape, target_shape):
    raw_aspect = max(raw_shape[:2]) / min(raw_shape[:2])
    target_aspect = max(target_shape[:2]) / min(target_shape[:2])
    return abs(raw_aspect - target_aspect) / target_aspect


def estimate_transform(raw_preview, target):
    h, w = target.shape[:2]
    scale = max(h, w) / max(raw_preview.shape[:2]) * 1.15
    small = cv2.resize(raw_preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(_equalized_gray(small), None)
    k2, d2 = sift.detectAndCompute(_equalized_gray(target), None)
    if d1 is None or d2 is None:
        return None, "no features"
    matches = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None, f"{len(good)} matches"
    src = np.float32([k1[m.queryIdx].pt for m in good]) / scale
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if matrix is None or inliers.sum() < MIN_INLIERS or inliers.mean() < MIN_INLIER_RATIO:
        return None, "too few inliers"
    cover = cv2.warpAffine(np.ones(raw_preview.shape[:2], np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST)
    if cover.mean() < MIN_COVER:
        return None, f"cover {cover.mean():.3f}"
    return matrix, "ok"


def warp_to_target(image, matrix, target_shape):
    h, w = target_shape[:2]
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
