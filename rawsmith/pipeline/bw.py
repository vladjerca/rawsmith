import cv2
import numpy as np

BW_SHARE = 0.05
BW_MIN_SCORE = 0.1
BW_MIX = np.array([0.40, 0.50, 0.10], dtype=np.float32)
BW_CONTRAST = 0.35


def bw_features(rgb):
    """Low-key share (lightness under 20), colour story (90th-percentile chroma / 100) and flat grey share
    (bright, nearly colourless areas such as an overcast sky)."""
    lab = cv2.cvtColor(np.ascontiguousarray(rgb.astype(np.float32)), cv2.COLOR_RGB2LAB)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    return {
        "low_key": float((lab[..., 0] < 20).mean()),
        "colour_story": float(np.percentile(chroma, 90) / 100),
        "flat_grey": float(((lab[..., 0] > 60) & (chroma < 6)).mean()),
    }


def bw_score(rgb):
    """Positive when a frame reads better as black and white: pools of light in deep shadow, little colour story,
    no big flat grey areas. Calibrated by eye on one 227-photo travel shoot (good: portraits in hard light, lit
    archways, dark alleys; poor: overcast canals and colourful foliage)."""
    f = bw_features(rgb)
    return f["low_key"] - 2.5 * f["colour_story"] - 0.5 * f["flat_grey"] + 0.1


def pick_bw(scores, series):
    """Paths to also render in black and white: the best-scoring frame of a series when it clears BW_MIN_SCORE,
    at most BW_SHARE of all frames (and at least one when any series qualifies)."""
    best = []
    for group in series:
        path = max(group, key=lambda s: scores[s.path]).path
        if scores[path] > BW_MIN_SCORE:
            best.append(path)
    limit = max(1, round(BW_SHARE * len(scores)))
    return set(sorted(best, key=lambda p: -scores[p])[:limit])


def to_black_and_white(rgb):
    """Lightroom-style black and white from the colour grade: a channel mix that keeps skin bright and deepens
    blue skies, then a gentle S-curve for punch."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    grey = linear @ BW_MIX
    grey = np.where(grey <= 0.0031308, grey * 12.92, 1.055 * np.power(np.maximum(grey, 0), 1 / 2.4) - 0.055)
    curved = grey + BW_CONTRAST * (grey - 0.5) * (1 - np.abs(2 * grey - 1))
    return np.repeat(np.clip(curved, 0, 1)[..., None], 3, axis=-1).astype(np.float32)
