import cv2
import numpy as np

WHITE_LIFT = 0.28
WHITE_DESATURATE = 0.65
FULL_LIFT_BELOW = 45.0
NO_LIFT_ABOVE = 75.0
WHITE_CHROMA = (13.0, 23.0)
MIN_WHITE_LIGHTNESS = 25.0
MIN_EYE_CONTRAST = 9.0
MIN_PALENESS = 0.75
MIN_IRIS_CONTRAST = 7.0


def eye_whites(lab, opening, iris):
    """How much each Lab pixel inside an eye opening is sclera: the lighter part of the eye with little colour. That
    leaves out lids and the pink corner (too colourful) and lashes, pupil and dark lenses (too dark). The marked iris
    only raises the bar: there a pixel has to be as light as the white itself, so a marker that landed beside the
    real iris does not cut a wedge into the white. A closed eye shows no iris darker than its white, or no
    pale part at all, and gets nothing."""
    inside = opening > 0.5
    nothing = np.zeros_like(opening)
    if inside.sum() < 40:
        return nothing
    lightness, chroma = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    pale = np.clip((WHITE_CHROMA[1] - chroma) / (WHITE_CHROMA[1] - WHITE_CHROMA[0]), 0, 1)
    values = np.clip(lightness[inside] * 2.55, 0, 255).astype(np.uint8)
    split = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0] / 2.55
    white = inside & (lightness > split) & (pale > 0.3) & (iris < 0.5)
    dark = inside & (lightness <= split)
    if white.sum() < 12 or dark.sum() < 12 or np.median(pale[white]) < MIN_PALENESS:
        return nothing
    level = np.median(lightness[white])
    if level < MIN_WHITE_LIGHTNESS or level - np.median(lightness[dark]) < MIN_EYE_CONTRAST:
        return nothing
    marked = inside & (iris > 0.5)
    if marked.any() and level - np.median(lightness[marked]) < MIN_IRIS_CONTRAST:
        return nothing
    light = np.clip((lightness - split) / max(0.6 * (level - split), 1.0), 0, 1)
    as_light_as_white = np.clip((lightness - level + 9) / 7, 0, 1)
    light = light * (1 - iris) + np.minimum(light, as_light_as_white) * iris
    soften = max(0.6, np.sqrt(inside.sum()) / 60)
    return cv2.GaussianBlur((light * pale * opening).astype(np.float32), (0, 0), soften)


def brighten_eye_whites(crop, whites, iris, strength):
    """Lifts the lightness of the whites of the eyes and takes out their colour cast, in place. Whites that are light
    already get less, so they keep their shading. whites and iris: soft
    (h, w) maps from the face landmarks; together they cover the eye openings."""
    if strength <= 0:
        return crop
    opening = np.minimum(whites + iris, 1)
    count, _, boxes, _ = cv2.connectedComponentsWithStats((opening > 0.1).astype(np.uint8))
    for x, y, w, h, _ in boxes[1:count]:
        part = np.s_[max(0, y - 4) : y + h + 4, max(0, x - 4) : x + w + 4]
        lab = cv2.cvtColor(np.ascontiguousarray(crop[part], dtype=np.float32), cv2.COLOR_RGB2LAB)
        amount = strength * eye_whites(lab, opening[part], iris[part])
        lightness = lab[..., 0]
        room = np.clip((NO_LIFT_ABOVE - lightness) / (NO_LIFT_ABOVE - FULL_LIFT_BELOW), 0, 1)
        lab[..., 0] = lightness * (1 + WHITE_LIFT * amount * room)
        lab[..., 1:] *= (1 - WHITE_DESATURATE * amount)[..., None]
        crop[part] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return crop
