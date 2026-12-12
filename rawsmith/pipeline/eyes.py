import cv2
import numpy as np

WHITE_LIFT = 0.28
WHITE_DESATURATE = 0.65
WHITE_CEILING = 86.0
WHITE_CHROMA = (13.0, 23.0)
MIN_WHITE_LIGHTNESS = 25.0


def eye_whites(lab, eye):
    """How much each Lab pixel inside an eye outline is sclera: the lighter part of the eye with little colour. That
    leaves out lids and the pink corner (too colourful) and lashes, pupil and dark lenses (too dark)."""
    inside = eye > 0.5
    if inside.sum() < 30:
        return np.zeros_like(eye)
    lightness, chroma = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    low, high = np.percentile(lightness[inside], (35, 62))
    if high < MIN_WHITE_LIGHTNESS:
        return np.zeros_like(eye)
    light = np.clip((lightness - low) / max(high - low, 1.0), 0, 1)
    pale = np.clip((WHITE_CHROMA[1] - chroma) / (WHITE_CHROMA[1] - WHITE_CHROMA[0]), 0, 1)
    soften = max(0.6, np.sqrt(inside.sum()) / 60)
    return cv2.GaussianBlur((light * pale * eye).astype(np.float32), (0, 0), soften)


def brighten_eye_whites(crop, eyes, strength):
    """Lifts the lightness of the whites of the eyes and takes out their colour cast, in place. eyes: soft (h, w) map
    of the eye openings without the iris."""
    count, _, boxes, _ = cv2.connectedComponentsWithStats((eyes > 0.1).astype(np.uint8))
    for x, y, w, h, _ in boxes[1:count]:
        part = np.s_[max(0, y - 4) : y + h + 4, max(0, x - 4) : x + w + 4]
        lab = cv2.cvtColor(np.ascontiguousarray(crop[part], dtype=np.float32), cv2.COLOR_RGB2LAB)
        amount = strength * eye_whites(lab, eyes[part])
        lightness = lab[..., 0]
        lab[..., 0] = np.maximum(lightness, np.minimum(lightness * (1 + WHITE_LIFT * amount), WHITE_CEILING))
        lab[..., 1:] *= (1 - WHITE_DESATURATE * amount)[..., None]
        crop[part] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return crop
