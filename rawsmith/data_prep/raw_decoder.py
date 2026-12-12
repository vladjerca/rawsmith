import io

import cv2
import numpy as np
import rawpy

RAW_EXTENSIONS = {".cr3", ".cr2", ".arw", ".nef", ".dng", ".raf"}


def decode_linear16(source, half_size=False):
    with rawpy.imread(source if isinstance(source, io.BytesIO) else str(source)) as raw:
        return raw.postprocess(
            output_bps=16,
            no_auto_bright=True,
            use_camera_wb=True,
            gamma=(1, 1),
            half_size=half_size,
        )


XYZ_FROM_SRGB = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
SENSOR_CLIP = 0.97
CHROMA_SCALE = 4
HEADROOM_MAX = 4.0
TRUST_FROM = 0.75
WHITE_FROM = 1.0
WHITE_FULL = 3.0
SOURCE_PEAK = (0.45, 0.7)
SOURCE_UNEVENNESS = (0.06, 0.2)
WARMTH_FAMILIES = (-1.5, -0.75, 0.0, 0.75, 1.5)
FIT_TOLERANCE = 0.2
NEUTRAL_PRIOR = 0.02


def srgb_from_camera(raw):
    """The decoder's own camera-to-linear-sRGB matrix, rebuilt from the camera's XYZ matrix the way LibRaw does."""
    cam_rgb = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3] @ XYZ_FROM_SRGB
    return np.linalg.pinv(cam_rgb / cam_rgb.sum(1, keepdims=True)).astype(np.float32)


def push_pull(values, weights):
    """Fills pixels with weight 0 from their nearest weighted neighbours, coarse levels filling the big holes. With no
    weight anywhere the fill is neutral (equal channels)."""
    h, w = weights.shape
    if min(h, w) <= 2:
        total = float(weights.sum())
        mean = (values * weights[..., None]).sum((0, 1)) / total if total > 1e-6 else np.full(values.shape[-1], 1 / values.shape[-1])
        return np.broadcast_to(mean, values.shape).astype(np.float32)
    size = (max(1, w // 2), max(1, h // 2))
    small_w = cv2.resize(weights, size, interpolation=cv2.INTER_AREA)
    small_v = cv2.resize(values * weights[..., None], size, interpolation=cv2.INTER_AREA) / np.maximum(small_w, 1e-6)[..., None]
    coarse = cv2.resize(push_pull(small_v, np.minimum(small_w * 4, 1)), (w, h), interpolation=cv2.INTER_LINEAR)
    return values * weights[..., None] + coarse * (1 - weights[..., None])


REMAP_ROW = 4096
STRIP_ROWS = 64
REBUILD_ROWS = 128


def sample_points(image, ys, xs):
    """Bilinear samples of an (h, w, c) image at many fractional points, through cv2.remap laid out in rows,
    since remap caps each side of its output at 32767."""
    count = len(ys)
    rows = -(-count // REMAP_ROW)
    pad = rows * REMAP_ROW - count
    map_x = np.pad(xs.astype(np.float32), (0, pad)).reshape(rows, REMAP_ROW)
    map_y = np.pad(ys.astype(np.float32), (0, pad)).reshape(rows, REMAP_ROW)
    sampled = cv2.remap(image.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return sampled.reshape(rows * REMAP_ROW, -1)[:count]


def channel_trust(cam, clip_level):
    """1 while a channel is well below the sensor clip, falling smoothly to 0 at the clip."""
    return np.clip((SENSOR_CLIP * clip_level - cam) / ((SENSOR_CLIP - TRUST_FROM) * clip_level), 0, 1)


def ramp(value, low, high):
    return np.clip((value - low) / (high - low), 0, 1)


def colour_sources(small, small_clipped, clip_level):
    """How far each unclipped pixel may lend its colour to a clipped area: bright and even ones only. A surface that
    runs into clipping is bright right up to it, while a dark building in front of a blown sky, or the blurred edge
    between them, belongs to something else."""
    peak = (small / clip_level).max(-1)
    window = np.ones((5, 5), np.uint8)
    unevenness = (cv2.dilate(peak, window) - cv2.erode(peak, window)) / np.maximum(peak, 1e-3)
    return (small_clipped == 0) * ramp(peak, *SOURCE_PEAK) * (1 - ramp(unevenness, *SOURCE_UNEVENNESS))


def spread(weights):
    """How close each pixel is to weighted ones: 1 on them, halving with every doubling of the distance."""
    h, w = weights.shape
    if min(h, w) <= 2:
        return np.full(weights.shape, weights.max(), np.float32)
    coarse = np.minimum(cv2.resize(weights, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA) * 4, 1)
    return np.maximum(weights, 0.5 * cv2.resize(spread(coarse), (w, h), interpolation=cv2.INTER_LINEAR))


def colour_fit(small, trust, chroma, clip_level):
    """How well a candidate colour explains each pixel's readings: channels in range should match it, and clipped
    ones can only be brighter than the clip. 1 is a perfect fit."""
    seen = (trust * chroma).sum(-1)
    level = (trust * small).sum(-1) / np.maximum(seen, 1e-6)
    predicted = np.maximum(level[..., None] * chroma, 1e-6)
    mismatch = trust * np.abs(np.log(predicted / np.maximum(small, 1e-6)))
    shortfall = (1 - trust) * np.maximum(np.log(np.minimum(small, clip_level) / predicted), 0)
    worst = np.maximum(mismatch, shortfall).max(-1)
    return np.where(seen > 1e-3, np.exp(-((worst / FIT_TOLERANCE) ** 2)), 1)


def borrowed_colour(small, small_clipped, clip_level):
    """Colour (channel shares) for clipped areas of a reduced frame. Nearby sources are split into families from warm
    to cool, and each pixel takes the ones that are close and explain what it still shows, so a blown sky does not
    pick up the sunlit wall below it."""
    chroma = small / np.maximum(small.sum(-1, keepdims=True), 1e-6)
    source = colour_sources(small, small_clipped, clip_level)
    warmth = np.log2(np.maximum(chroma[..., 2], 1e-4) / np.maximum(chroma[..., 0], 1e-4))
    warmth = np.clip(warmth, WARMTH_FAMILIES[0], WARMTH_FAMILIES[-1])
    step = WARMTH_FAMILIES[1] - WARMTH_FAMILIES[0]
    trust = channel_trust(small, clip_level)
    neutral = np.full(small.shape, 1 / 3, np.float32)
    weight = NEUTRAL_PRIOR * np.maximum(colour_fit(small, trust, neutral, clip_level), 1e-3)
    colour, total = neutral * weight[..., None], weight
    for centre in WARMTH_FAMILIES:
        member = (source * np.maximum(0, 1 - np.abs(warmth - centre) / step)).astype(np.float32)
        if member.max() <= 0:
            continue
        filled = push_pull(chroma, member)
        weight = spread(member) * colour_fit(small, trust, filled, clip_level)
        colour, total = colour + filled * weight[..., None], total + weight
    return (colour / total[..., None]).astype(np.float32)


def rebuild_clipped(cam, clip_level):
    """Where the sensor clipped a channel, rebuilds it from the channels still in range and the colour of the nearest
    bright, even unclipped area, then fades the result towards white as far as it is clipped and bright, and fully
    where no channel is left to tell its colour. Every step changes smoothly with the pixel values, so an area crossing from one clipped channel to three stays one gradient."""
    peak = np.empty(cam.shape[:2], np.float32)
    for top in range(0, len(cam), STRIP_ROWS):
        peak[top : top + STRIP_ROWS] = (cam[top : top + STRIP_ROWS] / clip_level).max(-1)
    touched = peak > TRUST_FROM
    if not touched.any():
        return cam
    h, w = touched.shape
    size = (max(1, w // CHROMA_SCALE), max(1, h // CHROMA_SCALE))
    small = cv2.resize(cam, size, interpolation=cv2.INTER_AREA)
    small_clipped = cv2.resize((peak >= SENSOR_CLIP).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    chroma = borrowed_colour(small, small_clipped, clip_level)
    for top in range(0, h, REBUILD_ROWS):
        strip = cam[top : top + REBUILD_ROWS]
        ys, xs = np.nonzero(touched[top : top + REBUILD_ROWS])
        if not len(ys):
            continue
        ratio = np.maximum(sample_points(chroma, (ys + top + 0.5) / CHROMA_SCALE - 0.5, (xs + 0.5) / CHROMA_SCALE - 0.5), 1e-4)
        ratio /= ratio.sum(-1, keepdims=True)
        pixels = strip[ys, xs]
        weight = channel_trust(pixels, clip_level)
        weight_sum = (weight * ratio).sum(-1)
        from_trusted = (weight * pixels).sum(-1) / np.maximum(weight_sum, 1e-6)
        at_least = ((1 - weight) * pixels / ratio).max(-1)
        brightness = np.where(weight_sum > 1e-4, np.maximum(from_trusted, at_least), at_least)
        rebuilt = weight * pixels + (1 - weight) * np.maximum(pixels, brightness[:, None] * ratio)
        fade = np.clip((rebuilt.mean(-1, keepdims=True) - WHITE_FROM) / (WHITE_FULL - WHITE_FROM), 0, 1)
        fade = fade * fade * (3 - 2 * fade) * (1 - weight.min(-1, keepdims=True))
        fade = np.maximum(fade, 1 - weight.max(-1, keepdims=True))
        strip[ys, xs] = rebuilt * (1 - fade) + rebuilt.max(-1, keepdims=True) * fade
    return cam


def decode_headroom16(source, half_size=False):
    """Linear sRGB that keeps the highlight range the plain decode clips: white balance no longer clips the red and
    blue channels early, and channels the sensor clipped are rebuilt. Returns (frame, scale) with
    linear = frame / 65535 * scale, where 1.0 matches decode_linear16's white."""
    with rawpy.imread(source if isinstance(source, io.BytesIO) else str(source)) as raw:
        wb = np.array(raw.camera_whitebalance[:3], dtype=np.float64)
        if wb.min() <= 0:
            wb = np.array(raw.daylight_whitebalance[:3], dtype=np.float64)
        cam = raw.postprocess(
            output_bps=16,
            no_auto_bright=True,
            use_camera_wb=True,
            gamma=(1, 1),
            half_size=half_size,
            highlight_mode=rawpy.HighlightMode.Ignore,
            output_color=rawpy.ColorSpace.raw,
        )
        matrix = srgb_from_camera(raw)
    clip_level = (wb / wb.min()).astype(np.float32)
    linear = cam.astype(np.float32)
    linear *= clip_level.max() / 65535
    linear = rebuild_clipped(linear, clip_level)
    strips = [slice(top, top + STRIP_ROWS) for top in range(0, len(linear), STRIP_ROWS)]
    scale = 1.0
    for rows in strips:
        strip = np.maximum(linear[rows] @ matrix.T, 0)
        linear[rows] = strip * np.minimum(1, HEADROOM_MAX / np.maximum(strip.max(-1, keepdims=True), HEADROOM_MAX))
        scale = max(scale, float(linear[rows].max()))
    for rows in strips:
        cam[rows] = linear[rows] * (65535 / scale) + 0.5
    return cam, scale


def decode_linear(path, half_size=False):
    return decode_linear16(path, half_size).astype(np.float32) / 65535.0


def decode_preview(path, half_size=True):
    with rawpy.imread(str(path)) as raw:
        return raw.postprocess(use_camera_wb=True, half_size=half_size, output_bps=8)
