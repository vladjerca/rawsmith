import cv2
import numpy as np

from rawsmith.pipeline.tone import strips

SKIN_REDNESS = 18.0
MAX_EASE = 0.35
YELLOW_SHARE = 0.4
SKIN_HUE = (5, 20, 58, 72)
SKIN_CHROMA = (5, 11, 42, 55)


def _plateau(value, rise_from, full_from, full_to, fall_to):
    """0 outside (rise_from, fall_to), 1 between full_from and full_to, straight ramps in between."""
    return np.clip(np.minimum((value - rise_from) / (full_from - rise_from), (fall_to - value) / (fall_to - full_to)), 0, 1)


def skin_likeness(lab):
    """How much each Lab pixel looks like skin: the red to orange hues at moderate colour strength, which leaves out
    grey clothes, vivid reds and yellow or orange objects."""
    a, b = lab[..., 1], lab[..., 2]
    return _plateau(np.degrees(np.arctan2(b, a)), *SKIN_HUE) * _plateau(np.hypot(a, b), *SKIN_CHROMA)


def face_redness(rgb, face):
    """Median Lab a* over the lit skin of a face box (x, y, w, h), or None when too little of it looks like skin."""
    x, y, w, h = face
    crop = rgb[max(0, y + h // 8) : y + h - h // 8, max(0, x + w // 6) : x + w - w // 6]
    if not crop.size:
        return None
    small = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    skin = (skin_likeness(lab) > 0.5) & (lab[..., 0] > np.percentile(lab[..., 0], 35))
    return float(np.median(lab[skin, 1])) if skin.mean() > 0.05 else None


def ease_red_skin(rgb, faces, person):
    """Calms skin that came out redder than SKIN_REDNESS, the typical Lab a* of faces in the owner's own edits. The
    largest face sets the amount, and all skin on people in the frame gets it, so a face still matches its neck and
    arms. Works in place and does nothing on normal skin."""
    if not faces or person is None:
        return rgb
    redness = face_redness(rgb, max(faces, key=lambda face: face[2]))
    if redness is None or redness <= SKIN_REDNESS:
        return rgb
    ease = min(MAX_EASE, 1 - SKIN_REDNESS / redness)
    for rows in strips(len(rgb)):
        if person[rows].max() <= 0:
            continue
        lab = cv2.cvtColor(np.ascontiguousarray(rgb[rows], dtype=np.float32), cv2.COLOR_RGB2LAB)
        amount = ease * skin_likeness(lab) * person[rows]
        lab[..., 1] *= 1 - amount
        lab[..., 2] *= 1 - YELLOW_SHARE * amount
        rgb[rows] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return rgb
