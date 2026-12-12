import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

RECOVER_START = 0.5
RECOVER_CEILING = 0.92
BASE_EPS = 0.02
IGNORE_SLACK = 1 / 100


def log_luma(linear):
    y = 0.2126 * linear[:, 0:1] + 0.7152 * linear[:, 1:2] + 0.0722 * linear[:, 2:3]
    return torch.log(y.clamp(min=1e-4))


def _box(x, radius):
    return F.avg_pool2d(F.pad(x, (radius,) * 4, mode="replicate"), 2 * radius + 1, stride=1)


def base_coefficients(linear, eps=BASE_EPS, sharpness=1, ignore=None):
    """Guided-filter coefficients (a, b) of log luma, so the edge-aware large-scale brightness at any resolution is
    a * log_luma + b with a and b resized to it. A higher sharpness separates contrast weaker than eps, which stays out
    of the base, more firmly from stronger edges, which the base follows so they leave no glow beside them.
    ignore: optional soft (n, 1, h, w) map of areas whose brightness must not count, such as people in dark clothes."""
    guide = log_luma(linear)
    radius = max(2, min(guide.shape[-2:]) // 40)
    average = lambda x: _box(x, radius)
    if ignore is not None:
        slack = max(1, round(max(guide.shape[-2:]) * IGNORE_SLACK))
        weight = 1 - F.max_pool2d(F.interpolate(ignore, size=guide.shape[-2:], mode="bilinear", align_corners=False), 2 * slack + 1, stride=1, padding=slack)
        weight = weight.clamp(min=1e-3)
        total = _box(weight, radius)
        average = lambda x: _box(x * weight, radius) / total
    mean = average(guide)
    var = average(guide * guide) - mean * mean
    a = var / (var + eps) if sharpness == 1 else 1 / (1 + (eps / var.clamp(min=1e-8)) ** sharpness)
    return average(a), average(mean - a * mean)


def recovery_multiplier(linear, a, b, gain, amount):
    """Per-pixel factor (at most 1) that pulls the large-scale brightness above RECOVER_START smoothly under
    RECOVER_CEILING, like Lightroom's Highlights slider, while the texture on top of it is kept."""
    base = a * log_luma(linear) + b + math.log(float(gain))
    start, span = math.log(RECOVER_START), math.log(RECOVER_CEILING / RECOVER_START)
    pulled = start + span * (1 - torch.exp(-(base - start) / span))
    return torch.exp(amount * (torch.where(base > start, pulled, base) - base))


DETAIL_START = 0.22
DETAIL_CEILING = 0.55
DETAIL_EPS = 0.4
DETAIL_SHARPNESS = 3
DETAIL_FULL = 0.5
DETAIL_BLEND = 0.8
SKY_BLEND = 0.4
NEED_LEVEL = 0.8
NEED_SHARE = (0.01, 0.06)
BRIGHT_SKY_SHARE = (0.01, 0.04)
NEUTRAL_KNEE = 0.85


@dataclass
class HighlightDetail:
    """What `keep_detail` needs for a frame, at any resolution: coefficients of a wide brightness base, so strong
    local contrast counts as detail, soft (n, 2, h, w) maps of background and sky (people are in neither), and how
    much the frame needs it, from 0 to 1."""

    coeffs: tuple
    zones: torch.Tensor
    need: float


def _smoothstep(x, start, stop):
    t = min(max((x - start) / (stop - start), 0), 1)
    return t * t * (3 - 2 * t)


def detail_need(linear, gain, zones):
    """1 when a good part of the frame besides people and sky is bright enough to lose its detail in the colour tables,
    0 when hardly any is. A pale, bright sky brings it back to 0: pulling one down draws outlines and smudges around
    blurred edges in front of it."""
    bright = (torch.exp(log_luma(linear)) * float(gain) > NEED_LEVEL).float()
    background, sky = (bright * F.interpolate(zones, size=bright.shape[-2:], mode="bilinear", align_corners=False)).mean((0, 2, 3)).tolist()
    return _smoothstep(background, *NEED_SHARE) * (1 - _smoothstep(sky, *BRIGHT_SKY_SHARE))


def neutral_render(linear):
    """Plain sRGB picture of a linear image, rolled off on its brightest channel so it keeps its hue."""
    encoded = torch.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear.clamp(min=1e-6) ** (1 / 2.4) - 0.055)
    peak = encoded.amax(1, keepdim=True).clamp(min=1e-6)
    span = 1 - NEUTRAL_KNEE
    rolled = torch.where(peak > NEUTRAL_KNEE, NEUTRAL_KNEE + span * torch.tanh((peak - NEUTRAL_KNEE) / span), peak)
    return encoded * rolled / peak


def keep_detail(linear, detail, gain, multiplier, amount):
    """The colour tables flatten everything near white and turn pale stone pink, so bright background and sky are
    brought down further before them. Both come down alike, since a difference draws a line where they meet; the sky
    keeps more of its grade. Returns (highlight factor, neutral render, its share of the final picture)."""
    background, sky = detail.zones[:, 0:1], detail.zones[:, 1:2]
    amount = amount * detail.need
    share = amount * (background + sky)
    base = detail.coeffs[0] * log_luma(linear) + detail.coeffs[1] + math.log(float(gain))
    start, span = math.log(DETAIL_START), math.log(DETAIL_CEILING / DETAIL_START)
    pulled = start + span * (1 - torch.exp(-(base - start).clamp(min=0) / span))
    deeper = torch.where(base > start, pulled - base, 0)
    factor = torch.exp(torch.log(multiplier) * (1 - share) + deeper * share)
    ramp = ((base - start) / math.log(DETAIL_FULL / DETAIL_START)).clamp(0, 1)
    return factor, neutral_render(linear * gain * factor), amount * (DETAIL_BLEND * background + SKY_BLEND * sky) * ramp * ramp * (3 - 2 * ramp)
