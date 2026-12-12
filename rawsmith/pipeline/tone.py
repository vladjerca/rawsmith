import cv2
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
STRIP_ROWS = 64


def strips(height):
    """Row slices covering an image. Full-size steps run strip by strip, because whole-image temporaries of a 33 MP
    frame take hundreds of MB each and push a parallel run into swap."""
    return [slice(top, min(top + STRIP_ROWS, height)) for top in range(0, height, STRIP_ROWS)]


def guided_smooth(image, radius, eps):
    """Edge-aware smoothing (guided filter with the image as its own guide), so bright areas do not bleed past edges."""
    box = lambda x: cv2.boxFilter(x, -1, (2 * radius + 1, 2 * radius + 1))
    mean = box(image)
    var = box(image * image) - mean * mean
    a = var / (var + eps)
    b = mean - a * mean
    return box(a) * image + box(b)


def resize_rows(small, size, rows):
    """The given rows of an (h, w, c) array scaled bilinearly to `size`, without building the full-size array."""
    height, width = size
    y = ((np.arange(height)[rows] + 0.5) * len(small) / height - 0.5).clip(0, len(small) - 1)
    above = y.astype(int)
    mix = (y - above).astype(np.float32)[:, None, None]
    band = small[above] * (1 - mix) + small[np.minimum(above + 1, len(small) - 1)] * mix
    return cv2.resize(band, (width, len(band)), interpolation=cv2.INTER_LINEAR)


OUTLINE_SIDE = 1024
OUTLINE_SLACK = 1 / 80
OUTLINE_EPS = 1e-4


def snap_outline(mask, rgb):
    """Full-size (h, w) version of a soft region mask with its outline moved onto the edges of the picture. The mask is
    shrunk by its usual error, then regrown with a guided filter that follows colour, so it stops at the hair instead
    of covering a rim of sky around it."""
    h, w = rgb.shape[:2]
    scale = min(1.0, OUTLINE_SIDE / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    guide = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    slack = max(1, round(max(size) * OUTLINE_SLACK))
    small = cv2.erode(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * slack + 1,) * 2))
    box = lambda x: cv2.blur(x, (4 * slack + 1,) * 2)
    mean_guide, mean_mask = box(guide), box(small)
    spread = lambda i, j: box(guide[..., i] * guide[..., j]).astype(np.float64) - mean_guide[..., i] * mean_guide[..., j] + (OUTLINE_EPS if i == j else 0)
    rr, rg, rb, gg, gb, bb = (spread(i, j) for i, j in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)])
    cross = box(guide * small[..., None]) - mean_guide * mean_mask[..., None]
    r, g, b = cross[..., 0], cross[..., 1], cross[..., 2]
    c_rr, c_rg, c_rb = gg * bb - gb * gb, rb * gb - rg * bb, rg * gb - rb * gg
    c_gg, c_gb, c_bb = rr * bb - rb * rb, rg * rb - rr * gb, rr * gg - rg * rg
    determinant = rr * c_rr + rg * c_rg + rb * c_rb
    slope = np.dstack([c_rr * r + c_rg * g + c_rb * b, c_rg * r + c_gg * g + c_gb * b, c_rb * r + c_gb * g + c_bb * b]) / determinant[..., None]
    offset = mean_mask - (slope * mean_guide).sum(-1)
    coefficients = box(np.dstack([slope, offset]).astype(np.float32))
    out = np.empty((h, w), np.float32)
    for rows in strips(h):
        slope_offset = resize_rows(coefficients, (h, w), rows)
        out[rows] = np.clip((slope_offset[..., :3] * rgb[rows]).sum(-1) + slope_offset[..., 3], 0, 1)
    return out


BRIGHT_SCENE_P90 = (0.6, 0.75)


def pull_highlights(rgb, amount, start=0.45, protect=None, out=None):
    """Darkens bright regions like Lightroom's Highlights slider: lowers lightness, keeps colour, follows edges.
    Full strength only on bright scenes (90th-percentile luma at or above BRIGHT_SCENE_P90[1]), none below [0].
    protect: optional (h, w) map in [0, 1] of areas to leave alone, such as people, whose skin goes matte otherwise.
    out: optional array to write into; it may be rgb itself."""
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
    out = np.empty((h, w, 3), np.float32) if out is None else out
    for rows in strips(h):
        weight = np.clip((base[rows] - start) / (1 - start), 0, 1) ** 1.5
        if protect is not None:
            weight = weight * (1 - np.clip(protect[rows], 0, 1))
        lab = cv2.cvtColor(np.ascontiguousarray(rgb[rows], dtype=np.float32), cv2.COLOR_RGB2LAB)
        lab[..., 0] *= 1 - amount * 0.4 * weight
        lab[..., 1:] *= (1 + amount * 0.35 * weight)[..., None]
        out[rows] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


SMALL_BLUR_SIGMA = 4


def wide_blur(image, sigma):
    """Gaussian blur of a single-channel image that runs a wide sigma on a smaller copy and scales it back up."""
    factor = int(sigma / SMALL_BLUR_SIGMA)
    if factor < 2:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    h, w = image.shape
    small = cv2.resize(image, (int(w / factor), int(h / factor)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / factor), (w, h), interpolation=cv2.INTER_LINEAR)


TEXTURE_SIGMA = 1 / 256
TEXTURE_SHADOW = (0.03, 0.12)


def restore_texture(rgb, amount, out=None):
    """Adds back fine local contrast like Lightroom's Texture slider: boosts luma detail finer than
    TEXTURE_SIGMA of the short side, keeps colour ratios, and leaves deep shadows (noise) alone.
    out: optional array to write into; it may be rgb itself."""
    if amount <= 0:
        return rgb
    luma = np.ascontiguousarray(rgb @ LUMA)
    blurred = wide_blur(luma, max(1.0, min(luma.shape) * TEXTURE_SIGMA))
    low, high = TEXTURE_SHADOW
    out = np.empty(rgb.shape, np.float32) if out is None else out
    for rows in strips(len(rgb)):
        y = luma[rows]
        weight = np.clip((y - low) / (high - low), 0, 1)
        ratio = 1 + amount * weight * (y - blurred[rows]) / np.maximum(y, 1e-3)
        out[rows] = np.clip(rgb[rows] * ratio[..., None], 0, 1)
    return out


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


def _radius(h, w, rows=slice(None)):
    x = np.arange(w, dtype=np.float32) / max(w - 1, 1) * 2 - 1
    y = np.arange(h, dtype=np.float32)[rows] / max(h - 1, 1) * 2 - 1
    return np.hypot(x[None, :], y[:, None]) / float(np.sqrt(2))


def add_vignette(rgb, amount, person=None, need=None, out=None):
    """Darkens the corners like Lightroom's post-crop vignette, shaped after the owner's own edits, scaled by how much
    the frame needs it (or a given need, so a series shares one) and kept off people near the edge.
    person: optional (h, w) map in [0, 1]. out: optional array to write into; it may be rgb itself."""
    if amount <= 0:
        return rgb
    strength = amount * (vignette_need(rgb) if need is None else need)
    if strength <= 0:
        return rgb
    h, w = rgb.shape[:2]

    def darkening(rows):
        t = np.clip((_radius(h, w, rows) - VIGNETTE_START) / (VIGNETTE_END - VIGNETTE_START), 0, 1)
        darken = strength * t * t * (3 - 2 * t)
        return darken if person is None else darken * (1 - VIGNETTE_PERSON_GUARD * np.clip(person[rows], 0, 1))

    lab = np.empty((h, w, 3), np.float32) if out is None else out
    removed = total = 0.0
    for rows in strips(h):
        lab[rows] = cv2.cvtColor(np.ascontiguousarray(rgb[rows], dtype=np.float32), cv2.COLOR_RGB2LAB)
        removed += float((darkening(rows) * lab[rows, :, 0]).sum())
        total += float(lab[rows, :, 0].sum())
    lift = VIGNETTE_CENTRE_LIFT * removed / max(total, 1e-3)
    spare_from, spare_to = VIGNETTE_LIFT_SPARE
    for rows in strips(h):
        strip = lab[rows].copy()
        lightness = strip[..., 0]
        spare_highlights = 1 - np.clip((lightness - spare_from) / (spare_to - spare_from), 0, 1)
        strip[..., 0] = np.minimum(lightness * (1 - darkening(rows) + lift * spare_highlights), 100)
        lab[rows] = np.clip(cv2.cvtColor(strip, cv2.COLOR_LAB2RGB), 0, 1)
    return lab
