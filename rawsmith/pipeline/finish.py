from dataclasses import dataclass

import cv2
import numpy as np

STATS_SIDE = 512


@dataclass
class FinishTargets:
    median_lo: float = 25.0
    median_hi: float = 57.0
    median_mean: float = 39.4
    contrast: float = 20.7
    chroma: float = 11.8
    max_contrast_gain: float = 1.35
    max_chroma_gain: float = 1.8


def _stats(lab):
    scale = STATS_SIDE / max(lab.shape[:2])
    small = cv2.resize(lab, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else lab
    L = small[..., 0]
    return float(np.median(L)), float(L.std()), float(np.hypot(small[..., 1], small[..., 2]).mean())


def finish(rgb, strength=1.0, targets=FinishTargets(), exposure_strength=None):
    """Pull a graded float sRGB image toward the owner's typical exposure, contrast and colour strength."""
    exposure_strength = strength if exposure_strength is None else exposure_strength
    if strength <= 0 and exposure_strength <= 0:
        return rgb
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2LAB)
    median, contrast, chroma = _stats(lab)
    L = lab[..., 0]

    goal = np.clip(median, targets.median_lo, targets.median_hi)
    goal += 0.3 * (targets.median_mean - goal)
    goal = median + exposure_strength * (goal - median)
    gamma = np.log(np.clip(goal, 1, 99) / 100) / np.log(np.clip(median, 1, 99) / 100)
    L = 100 * np.power(np.clip(L, 0, 100) / 100, gamma)

    k = np.clip(targets.contrast / max(contrast, 1e-3), 1.0, targets.max_contrast_gain) ** strength
    pivot = goal / 100
    x = L / 100
    lifted = np.where(x < pivot, pivot * np.power(x / max(pivot, 1e-3), k), 1 - (1 - pivot) * np.power((1 - x) / max(1 - pivot, 1e-3), k))
    lab[..., 0] = 100 * lifted

    f = np.clip(targets.chroma / max(chroma, 1e-3), 1.0, targets.max_chroma_gain) ** strength
    c = np.hypot(lab[..., 1], lab[..., 2])
    boost = 1 + (f - 1) * 1.4 * (1 - np.minimum(c / 50, 1))
    lab[..., 1] *= boost
    lab[..., 2] *= boost
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
