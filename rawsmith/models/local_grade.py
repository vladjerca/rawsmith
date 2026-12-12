import threading

import torch
import torch.nn as nn
import torch.nn.functional as F

from rawsmith.models.adaptive_lut import AdaptiveLUT, apply_lut, log_encode, shoulder
from rawsmith.models.recovery import base_coefficients, keep_detail, recovery_multiplier
from rawsmith.models.regions import RegionSegmenter, regions_to_weights
from rawsmith.models.svdlut import crop_grid

GRID_XY = 16
GRID_LUMA = 8
AFFINE = 12
REGIONS = 3
RENDER_SMOOTH_PASSES = 2
LOOK_SMOOTH_PASSES = 6
HIGHLIGHT_LIMIT = 0.95
MEDIAN_LIMIT = 0.55
HIGHLIGHT_MIN_GAIN = 0.35


def conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2))


class GridNet(nn.Module):
    """Predicts a bilateral grid of per-cell 3x4 colour transforms from a 256px view of the input and base grade."""

    def __init__(self, width=32, n_moods=0, regions=False):
        super().__init__()
        self.n_moods = n_moods
        self.n_grids = REGIONS if regions else 1
        self.splat = nn.Sequential(conv(8 if regions else 6, width, 2), conv(width, width * 2, 2), conv(width * 2, width * 4, 2), conv(width * 4, width * 8, 2))
        self.local = nn.Sequential(conv(width * 8, width * 8), nn.Conv2d(width * 8, width * 8, 3, 1, 1))
        self.global_path = nn.Sequential(conv(width * 8, width * 8, 2), conv(width * 8, width * 8, 2), nn.AdaptiveAvgPool2d(1))
        self.global_fc = nn.Sequential(nn.Linear(width * 8, width * 8), nn.LeakyReLU(0.2), nn.Linear(width * 8, width * 8))
        self.out = nn.Conv2d(width * 8, AFFINE * GRID_LUMA * self.n_grids, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if n_moods:
            self.mood_embed = nn.Embedding(n_moods, width * 8)
            nn.init.zeros_(self.mood_embed.weight)
            self.mood_fc = nn.Linear(width * 8, n_moods)

    def forward(self, thumb, mood=None):
        """Returns (grid, mood logits or None). With moods, mood=None grades with the predicted mood."""
        x = self.splat(thumb)
        pooled = self.global_path(x).flatten(1)
        g = self.global_fc(pooled)
        logits = None
        if self.n_moods:
            logits = self.mood_fc(pooled)
            g = g + self.mood_embed(logits.argmax(1) if mood is None else mood)
        x = F.leaky_relu(self.local(x) + g[..., None, None], 0.2)
        n = thumb.shape[0]
        return self.out(x).view(n, AFFINE * self.n_grids, GRID_LUMA, GRID_XY, GRID_XY), logits


class Guide(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, hidden, 1), nn.LeakyReLU(0.2), nn.Conv2d(hidden, 1, 1))

    def forward(self, image):
        luma = 0.299 * image[:, :1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        return torch.tanh(self.net(image) + (luma * 2 - 1) * 2)


def apply_affine_grid(grid, guide, image):
    n, _, h, w = image.shape
    ys = torch.linspace(-1, 1, h, device=image.device).view(1, h, 1).expand(n, h, w)
    xs = torch.linspace(-1, 1, w, device=image.device).view(1, 1, w).expand(n, h, w)
    coords = torch.stack([xs, ys, guide[:, 0]], dim=-1).unsqueeze(1)
    coeffs = F.grid_sample(grid, coords, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2)
    coeffs = coeffs.view(n, 3, 4, h, w)
    return image + (coeffs[:, :, :3] * image.unsqueeze(1)).sum(2) + coeffs[:, :, 3]


def smooth_volume(volume, passes):
    for _ in range(passes):
        volume = F.avg_pool3d(F.pad(volume, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return volume


def hue_shoulder(graded):
    """Roll highlights off on the brightest channel and scale the others with it, so bright skies keep their hue."""
    peak = graded.amax(1, keepdim=True).clamp(min=1e-6)
    return (graded * shoulder(peak) / peak).clamp(0, 1)


class LocalGrade(nn.Module):
    def __init__(self, n_luts=3, size=33, thumb=256, n_moods=0, regions=False):
        super().__init__()
        self.regions = regions
        self._segmenter = None
        self._segmenter_lock = threading.Lock()
        self.lut = AdaptiveLUT(n_luts=n_luts, size=size, thumb=thumb)
        self.grid_net = GridNet(n_moods=n_moods, regions=regions)
        if n_moods:
            self.mood_luts = nn.Parameter(torch.zeros(n_moods, 3, size, size, size))
        self.guide = Guide()
        self.thumb = thumb
        self.render_fixes = False
        self.look_strength = 1.0
        self.recover = 0.0
        self.highlight_detail = 0.0

    @property
    def basis(self):
        return self.lut.basis

    def segment(self, linear):
        """Sky and person maps (N,2,h,w) for a linear image; only for models built with regions."""
        with self._segmenter_lock:
            if self._segmenter is None:
                self._segmenter = RegionSegmenter(next(self.parameters()).device)
            return self._segmenter(linear).to(linear.device)

    def region_weights(self, maps, size):
        return regions_to_weights(F.interpolate(maps, size=size, mode="bilinear", align_corners=False))

    def fused(self, linear, mood=None, maps=None):
        lut, grid, _ = self.fused_with_logits(linear, mood, maps)
        return lut, grid

    def fused_with_logits(self, linear, mood=None, maps=None):
        lut, _ = self.lut.fused_lut(linear)
        encoded = F.interpolate(log_encode(linear), size=(self.thumb, self.thumb), mode="bilinear", antialias=True)
        base = shoulder(apply_lut(lut, encoded))
        net_input = [encoded, base]
        if self.regions:
            maps = self.segment(linear) if maps is None else maps
            net_input.append(F.interpolate(maps, size=(self.thumb, self.thumb), mode="bilinear", align_corners=False))
        grid, logits = self.grid_net(torch.cat(net_input, 1), mood)
        if logits is not None:
            look = self.mood_luts[logits.argmax(1) if mood is None else mood]
            if self.render_fixes:
                look = smooth_volume(look, LOOK_SMOOTH_PASSES)
            lut = lut + self.look_strength * look
        if self.render_fixes:
            return smooth_volume(lut, RENDER_SMOOTH_PASSES), smooth_volume(grid, RENDER_SMOOTH_PASSES), logits
        return lut, grid, logits

    def _ungraded_top(self, lut, grid, source_linear, gain, weights=None, coeffs=None, detail=None):
        source = source_linear * gain
        if coeffs is not None:
            factor = recovery_multiplier(source_linear, *coeffs, gain, self.recover)
            if detail is not None:
                factor, neutral, share = keep_detail(source_linear, detail, gain, factor, self.highlight_detail)
            source = source * factor
        base = shoulder(apply_lut(lut, log_encode(source)))
        guide = self.guide(base)
        if not self.regions:
            return apply_affine_grid(grid, guide, base)
        n = grid.shape[0]
        grids = grid.view(n, REGIONS, AFFINE, *grid.shape[2:])
        graded = sum(weights[:, r : r + 1] * apply_affine_grid(grids[:, r], guide, base) for r in range(REGIONS))
        return graded if detail is None else graded + share * (neutral - graded)

    def recovery_coeffs(self, linear):
        return base_coefficients(linear) if self.render_fixes and self.recover > 0 else None

    def highlight_gain(self, lut, grid, thumb, weights=None):
        """Largest gain in [HIGHLIGHT_MIN_GAIN, 1] that keeps the 99th percentile of the brightest channel under
        HIGHLIGHT_LIMIT and the median luma under MEDIAN_LIMIT."""
        coeffs = self.recovery_coeffs(thumb)

        def too_bright(gain):
            graded = self._ungraded_top(lut, grid, thumb, gain, weights, coeffs)
            luma = 0.2126 * graded[:, 0] + 0.7152 * graded[:, 1] + 0.0722 * graded[:, 2]
            return torch.quantile(graded.amax(1).flatten(), 0.99) > HIGHLIGHT_LIMIT or luma.median() > MEDIAN_LIMIT

        if not too_bright(1.0):
            return 1.0
        lo, hi = HIGHLIGHT_MIN_GAIN, 1.0
        for _ in range(10):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if too_bright(mid) else (mid, hi)
        return lo

    def grade(self, lut, grid, source_linear, gain=1.0, weights=None, coeffs=None, detail=None):
        graded = self._ungraded_top(lut, grid, source_linear, gain, weights, coeffs, detail)
        return hue_shoulder(graded) if self.render_fixes else shoulder(graded)

    def forward(self, linear, full=None, crop_box=None, mood=None, maps=None, crop_maps=None):
        headroom, linear = linear, linear.clamp(max=1)
        if self.regions and maps is None:
            maps = self.segment(linear)
        lut, grid, logits = self.fused_with_logits(linear, mood, maps)
        source = headroom if full is None else full
        weights = None
        if self.regions:
            weights = regions_to_weights(crop_maps) if crop_maps is not None else self.region_weights(maps, source.shape[-2:])
        gain = 1.0
        if self.render_fixes:
            thumb = F.interpolate(linear, size=(self.thumb, self.thumb), mode="bilinear", antialias=True)
            gain = self.highlight_gain(lut, grid, thumb, self.region_weights(maps, thumb.shape[-2:]) if self.regions else None)
        if crop_box is not None:
            grid = crop_grid(grid, crop_box)
        return self.grade(lut, grid, source, gain, weights, self.recovery_coeffs(source)), lut, logits


def expand_state_to_regions(state):
    """Turns a single-grid LocalGrade state into a three-region one that grades identically: the new map inputs
    start at zero and every region starts with the old grid head."""
    state = dict(state)
    first = state["grid_net.splat.0.0.weight"]
    state["grid_net.splat.0.0.weight"] = torch.cat([first, torch.zeros(first.shape[0], 2, *first.shape[2:])], 1)
    for key in ("grid_net.out.weight", "grid_net.out.bias"):
        state[key] = state[key].repeat(REGIONS, *[1] * (state[key].dim() - 1))
    return state
