import math

import torch
import torch.nn.functional as F

RECOVER_START = 0.5
RECOVER_CEILING = 0.92
BASE_EPS = 0.02


def log_luma(linear):
    y = 0.2126 * linear[:, 0:1] + 0.7152 * linear[:, 1:2] + 0.0722 * linear[:, 2:3]
    return torch.log(y.clamp(min=1e-4))


def _box(x, radius):
    return F.avg_pool2d(F.pad(x, (radius,) * 4, mode="replicate"), 2 * radius + 1, stride=1)


def base_coefficients(linear, eps=BASE_EPS):
    """Guided-filter coefficients (a, b) of log luma, so the edge-aware large-scale brightness at any resolution is
    a * log_luma + b with a and b resized to it."""
    guide = log_luma(linear)
    radius = max(2, min(guide.shape[-2:]) // 40)
    mean = _box(guide, radius)
    var = _box(guide * guide, radius) - mean * mean
    a = var / (var + eps)
    return _box(a, radius), _box(mean - a * mean, radius)


def recovery_multiplier(linear, a, b, gain, amount):
    """Per-pixel factor (at most 1) that pulls the large-scale brightness above RECOVER_START smoothly under
    RECOVER_CEILING, like Lightroom's Highlights slider, while the texture on top of it is kept."""
    base = a * log_luma(linear) + b + math.log(float(gain))
    start, span = math.log(RECOVER_START), math.log(RECOVER_CEILING / RECOVER_START)
    pulled = start + span * (1 - torch.exp(-(base - start) / span))
    return torch.exp(amount * (torch.where(base > start, pulled, base) - base))
