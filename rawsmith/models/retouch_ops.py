import cv2
import numpy as np

IRIS_EV = 0.25
IRIS_VIBRANCE = 0.08
IRIS_WARMTH = 0.01
SCLERA_TEETH_EV = 0.10
SCLERA_TEETH_DESAT = 0.12


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def exposure(rgb, ev):
    return linear_to_srgb(srgb_to_linear(rgb) * 2**ev)


def blend(base, edited, mask, strength=1.0):
    a = (mask * strength)[..., None]
    return base * (1 - a) + edited * a


def high_pass_sharpen(rgb, radius, amount):
    blur = cv2.GaussianBlur(rgb, (0, 0), radius)
    return np.clip(rgb + amount * (rgb - blur), 0, 1)


def vibrance(rgb, amount):
    gray = rgb.mean(axis=2, keepdims=True)
    sat = rgb.max(axis=2, keepdims=True) - rgb.min(axis=2, keepdims=True)
    return np.clip(gray + (rgb - gray) * (1 + amount * (1 - sat)), 0, 1)


def desaturate_warm(rgb, amount):
    hsv = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0]
    warm = ((hue < 70) | (hue > 330)).astype(np.float32)
    hsv[..., 1] *= 1 - amount * warm
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def enhance_iris(rgb, face_px):
    out = high_pass_sharpen(exposure(rgb, IRIS_EV), max(1.0, face_px / 120), 0.6)
    out = vibrance(out, IRIS_VIBRANCE)
    return np.clip(out + np.array([IRIS_WARMTH, IRIS_WARMTH / 2, -IRIS_WARMTH], np.float32), 0, 1)


def clean_sclera_teeth(rgb):
    return desaturate_warm(exposure(rgb, SCLERA_TEETH_EV), SCLERA_TEETH_DESAT)


def frequency_separation(rgb, face_px, strength):
    sigma = max(2.0, face_px / 60)
    low = cv2.bilateralFilter(rgb.astype(np.float32), 0, 0.08, sigma)
    high = rgb - low
    smooth_low = cv2.bilateralFilter(low, 0, 0.12, sigma * 3)
    return np.clip(low + strength * (smooth_low - low) + high, 0, 1)


def smooth_skin(rgb, skin, face_px, strength):
    """Frequency separation blended in by the skin mask, run only on the part of the crop that can reach skin."""
    ys, xs = np.nonzero(skin.any(1))[0], np.nonzero(skin.any(0))[0]
    if not len(ys):
        return rgb
    reach = int(max(2.0, face_px / 60) * 6) + 2
    box = np.s_[max(0, ys[0] - reach) : ys[-1] + reach + 1, max(0, xs[0] - reach) : xs[-1] + reach + 1]
    out = rgb.copy()
    out[box] = blend(rgb[box], frequency_separation(rgb[box], face_px, 0.7), skin[box], strength)
    return out


def retouch_face(crop, masks, face_px, strength, skin_residual=None):
    if skin_residual is None:
        out = smooth_skin(crop, masks.skin, face_px, strength)
    else:
        out = skin_residual(crop, masks.skin, strength)
    out = blend(out, enhance_iris(out, face_px), masks.iris, strength)
    out = blend(out, clean_sclera_teeth(out), np.maximum(masks.sclera, masks.teeth), strength)
    return out
