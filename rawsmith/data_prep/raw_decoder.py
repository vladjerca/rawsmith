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
CHROMA_MIN_SUM = 0.02
HEADROOM_MAX = 4.0
TRUST_FROM = 0.75
WHITE_FROM = 1.0
WHITE_FULL = 3.0
LIT_SOURCE = 0.4


def srgb_from_camera(raw):
    """The decoder's own camera-to-linear-sRGB matrix, rebuilt from the camera's XYZ matrix the way LibRaw does."""
    cam_rgb = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3] @ XYZ_FROM_SRGB
    return np.linalg.pinv(cam_rgb / cam_rgb.sum(1, keepdims=True)).astype(np.float32)


def push_pull(values, weights):
    """Fills pixels with weight 0 from their nearest weighted neighbours, coarse levels filling the big holes."""
    h, w = weights.shape
    if min(h, w) <= 2:
        total = max(float(weights.sum()), 1e-6)
        return np.broadcast_to((values * weights[..., None]).sum((0, 1)) / total, values.shape).astype(np.float32)
    size = (max(1, w // 2), max(1, h // 2))
    small_w = cv2.resize(weights, size, interpolation=cv2.INTER_AREA)
    small_v = cv2.resize(values * weights[..., None], size, interpolation=cv2.INTER_AREA) / np.maximum(small_w, 1e-6)[..., None]
    coarse = cv2.resize(push_pull(small_v, np.minimum(small_w * 4, 1)), (w, h), interpolation=cv2.INTER_LINEAR)
    return values * weights[..., None] + coarse * (1 - weights[..., None])


def sample_bilinear(image, ys, xs):
    h, w = image.shape[:2]
    y0, x0 = np.clip(np.floor(ys).astype(int), 0, h - 1), np.clip(np.floor(xs).astype(int), 0, w - 1)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = np.clip(ys - y0, 0, 1)[:, None], np.clip(xs - x0, 0, 1)[:, None]
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    return top * (1 - fy) + (image[y1, x0] * (1 - fx) + image[y1, x1] * fx) * fy


def channel_trust(cam, clip_level):
    """1 while a channel is well below the sensor clip, falling smoothly to 0 at the clip."""
    return np.clip((SENSOR_CLIP * clip_level - cam) / ((SENSOR_CLIP - TRUST_FROM) * clip_level), 0, 1)


def rebuild_clipped(cam, clip_level):
    """Where the sensor clipped a channel, rebuilds it from the channels still in range and the colour of the nearest
    lit unclipped area, then fades the result towards white as far as it is clipped and bright. Every step changes
    smoothly with the pixel values, so an area crossing from one clipped channel to three stays one gradient."""
    trust = channel_trust(cam, clip_level)
    touched = trust.min(-1) < 1
    if not touched.any():
        return cam
    h, w = touched.shape
    size = (max(1, w // CHROMA_SCALE), max(1, h // CHROMA_SCALE))
    small = cv2.resize(cam, size, interpolation=cv2.INTER_AREA)
    small_clipped = cv2.resize((cam >= SENSOR_CLIP * clip_level).any(-1).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    total = small.sum(-1, keepdims=True)
    lit = np.clip((small / clip_level).max(-1) / LIT_SOURCE, 0, 1)
    source = ((small_clipped == 0) & (total[..., 0] > CHROMA_MIN_SUM)) * np.maximum(lit, 1e-3)
    chroma = push_pull(small / np.maximum(total, 1e-6), source.astype(np.float32))
    ys, xs = np.nonzero(touched)
    ratio = np.maximum(sample_bilinear(chroma, (ys + 0.5) / CHROMA_SCALE - 0.5, (xs + 0.5) / CHROMA_SCALE - 0.5), 1e-4)
    ratio /= ratio.sum(-1, keepdims=True)
    pixels, weight = cam[ys, xs], trust[ys, xs]
    weight_sum = (weight * ratio).sum(-1)
    from_trusted = (weight * pixels).sum(-1) / np.maximum(weight_sum, 1e-6)
    at_least = ((1 - weight) * pixels / ratio).max(-1)
    brightness = np.where(weight_sum > 1e-4, np.maximum(from_trusted, at_least), at_least)
    rebuilt = weight * pixels + (1 - weight) * np.maximum(pixels, brightness[:, None] * ratio)
    fade = np.clip((rebuilt.mean(-1, keepdims=True) - WHITE_FROM) / (WHITE_FULL - WHITE_FROM), 0, 1)
    fade = fade * fade * (3 - 2 * fade) * (1 - weight.min(-1, keepdims=True))
    cam[ys, xs] = rebuilt * (1 - fade) + rebuilt.max(-1, keepdims=True) * fade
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
    cam = rebuild_clipped(cam.astype(np.float32) * (clip_level.max() / 65535), clip_level)
    linear = np.clip(cam @ matrix.T, 0, HEADROOM_MAX)
    scale = max(1.0, float(linear.max()))
    return (linear * (65535 / scale) + 0.5).astype(np.uint16), scale


def decode_linear(path, half_size=False):
    return decode_linear16(path, half_size).astype(np.float32) / 65535.0


def decode_preview(path, half_size=True):
    with rawpy.imread(str(path)) as raw:
        return raw.postprocess(use_camera_wb=True, half_size=half_size, output_bps=8)
