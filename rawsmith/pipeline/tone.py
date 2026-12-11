import cv2
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def guided_smooth(image, radius, eps):
    """Edge-aware smoothing (guided filter with the image as its own guide), so bright areas do not bleed past edges."""
    box = lambda x: cv2.boxFilter(x, -1, (2 * radius + 1, 2 * radius + 1))
    mean = box(image)
    var = box(image * image) - mean * mean
    a = var / (var + eps)
    b = mean - a * mean
    return box(a) * image + box(b)


BRIGHT_SCENE_P90 = (0.6, 0.75)


def pull_highlights(rgb, amount, start=0.45, protect=None):
    """Darkens bright regions like Lightroom's Highlights slider: lowers lightness, keeps colour, follows edges.
    Full strength only on bright scenes (90th-percentile luma at or above BRIGHT_SCENE_P90[1]), none below [0].
    protect: optional (h, w) map in [0, 1] of areas to leave alone, such as people, whose skin goes matte otherwise."""
    if amount <= 0:
        return rgb
    h, w = rgb.shape[:2]
    scale = max(1, max(h, w) // 1024)
    small = cv2.resize(np.ascontiguousarray(rgb @ LUMA), (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    low, high = BRIGHT_SCENE_P90
    amount *= float(np.clip((np.percentile(small, 90) - low) / (high - low), 0, 1))
    if amount <= 0:
        return rgb
    base = cv2.resize(guided_smooth(small, max(4, min(small.shape) // 40), 1e-3), (w, h), interpolation=cv2.INTER_LINEAR)
    weight = np.clip((base - start) / (1 - start), 0, 1) ** 1.5
    if protect is not None:
        weight = weight * (1 - np.clip(protect, 0, 1))
    lab = cv2.cvtColor(np.ascontiguousarray(rgb.astype(np.float32)), cv2.COLOR_RGB2LAB)
    lab[..., 0] *= 1 - amount * 0.4 * weight
    lab[..., 1:] *= (1 + amount * 0.35 * weight)[..., None]
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)


TEXTURE_SIGMA = 1 / 256
TEXTURE_SHADOW = (0.03, 0.12)


def restore_texture(rgb, amount):
    """Adds back fine local contrast like Lightroom's Texture slider: boosts luma detail finer than
    TEXTURE_SIGMA of the short side, keeps colour ratios, and leaves deep shadows (noise) alone."""
    if amount <= 0:
        return rgb
    luma = np.ascontiguousarray(rgb @ LUMA)
    detail = luma - cv2.GaussianBlur(luma, (0, 0), max(1.0, min(luma.shape) * TEXTURE_SIGMA))
    low, high = TEXTURE_SHADOW
    weight = np.clip((luma - low) / (high - low), 0, 1)
    ratio = 1 + amount * weight * detail / np.maximum(luma, 1e-3)
    return np.clip(rgb * ratio[..., None], 0, 1)


VIGNETTE_START = 0.6
VIGNETTE_END = 1.0
VIGNETTE_PERSON_GUARD = 0.8
VIGNETTE_CENTRE_LIFT = 1.0
VIGNETTE_LIFT_SPARE = (60.0, 90.0)


def vignette_need(rgb):
    """0 when the frame edges are already much darker than the centre, 1 when they are about as bright or brighter."""
    small = cv2.resize(np.ascontiguousarray(rgb @ LUMA), (256, 256), interpolation=cv2.INTER_AREA)
    ring = _radius(256, 256)
    centre, edge = small[ring < 0.5].mean(), small[ring > 0.75].mean()
    return float(np.clip((edge / max(centre, 1e-3) - VIGNETTE_NEED[0]) / (VIGNETTE_NEED[1] - VIGNETTE_NEED[0]), 0, 1))


VIGNETTE_NEED = (0.5, 0.9)


def _radius(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.hypot(xx / max(w - 1, 1) * 2 - 1, yy / max(h - 1, 1) * 2 - 1) / np.sqrt(2)


def add_vignette(rgb, amount, person=None, need=None):
    """Darkens the corners like Lightroom's post-crop vignette, shaped after the owner's own edits, scaled by how much
    the frame needs it (or a given need, so a series shares one) and kept off people near the edge.
    person: optional (h, w) map in [0, 1]."""
    if amount <= 0:
        return rgb
    strength = amount * (vignette_need(rgb) if need is None else need)
    if strength <= 0:
        return rgb
    h, w = rgb.shape[:2]
    t = np.clip((_radius(h, w) - VIGNETTE_START) / (VIGNETTE_END - VIGNETTE_START), 0, 1)
    darken = strength * t * t * (3 - 2 * t)
    if person is not None:
        darken *= 1 - VIGNETTE_PERSON_GUARD * np.clip(person, 0, 1)
    lab = cv2.cvtColor(np.ascontiguousarray(rgb.astype(np.float32)), cv2.COLOR_RGB2LAB)
    lift = VIGNETTE_CENTRE_LIFT * float((darken * lab[..., 0]).sum() / max(lab[..., 0].sum(), 1e-3))
    spare_highlights = 1 - np.clip((lab[..., 0] - VIGNETTE_LIFT_SPARE[0]) / (VIGNETTE_LIFT_SPARE[1] - VIGNETTE_LIFT_SPARE[0]), 0, 1)
    lab[..., 0] = np.minimum(lab[..., 0] * (1 - darken + lift * spare_highlights), 100)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
