import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_GAIN = 64.0
TARGET_MEDIAN = 0.09
MAX_AUTO_GAIN = 8.0
MAX_EV = 2.0
_LUMA = (0.2126, 0.7152, 0.0722)


def auto_gain(linear):
    luma = sum(w * linear[:, i] for i, w in enumerate(_LUMA))
    median = luma.flatten(1).median(dim=1).values.clamp(min=1e-4)
    return (TARGET_MEDIAN / median).clamp(1 / MAX_AUTO_GAIN, MAX_AUTO_GAIN).view(-1, 1, 1, 1)


def log_encode(linear):
    return torch.log1p(LOG_GAIN * linear.clamp(min=0)) / math.log1p(LOG_GAIN)


SHOULDER_KNEE = 0.75


def shoulder(graded):
    """Roll values above the knee smoothly into [knee, 1) instead of clipping them at white."""
    span = 1 - SHOULDER_KNEE
    rolled = SHOULDER_KNEE + span * torch.tanh((graded - SHOULDER_KNEE) / span)
    return torch.where(graded > SHOULDER_KNEE, rolled, graded).clamp(min=0)


def identity_lut(size):
    axis = torch.linspace(0, 1, size)
    b, g, r = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack([r, g, b])


def apply_lut(lut, image):
    """lut: (N,3,D,D,D) indexed [b,g,r]; image: (N,3,H,W) in [0,1]."""
    grid = image.permute(0, 2, 3, 1).unsqueeze(1) * 2 - 1
    out = F.grid_sample(lut, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.squeeze(2)


class WeightPredictor(nn.Module):
    def __init__(self, n_luts, width=32):
        super().__init__()
        layers, ch = [], 3
        for out_ch in (width // 2, width, width * 2, width * 4, width * 4):
            layers += [nn.Conv2d(ch, out_ch, 3, stride=2, padding=1), nn.LeakyReLU(0.2), nn.InstanceNorm2d(out_ch, affine=True)]
            ch = out_ch
        self.features = nn.Sequential(*layers, nn.Dropout(0.5), nn.AdaptiveAvgPool2d(2))
        self.head = nn.Linear(ch * 4, n_luts)

    def forward(self, thumb):
        return self.head(self.features(thumb).flatten(1))


class AdaptiveLUT(nn.Module):
    def __init__(self, n_luts=3, size=33, thumb=256, exposure=False, auto_exposure=True):
        super().__init__()
        self.thumb = thumb
        self.n_luts = n_luts
        self.exposure = exposure
        self.auto_exposure = auto_exposure
        basis = torch.zeros(n_luts, 3, size, size, size)
        basis[0] = identity_lut(size)
        self.basis = nn.Parameter(basis)
        self.predictor = WeightPredictor(n_luts + int(exposure))
        with torch.no_grad():
            self.predictor.head.bias.zero_()
            self.predictor.head.bias[0] = 1.0
            if exposure:
                self.predictor.head.weight[n_luts].mul_(0.1)

    def grade_params(self, linear):
        """Returns (fused LUT, LUT weights, linear gain of shape (N,1,1,1)) for a downscaled linear image."""
        gain = auto_gain(linear) if self.exposure and self.auto_exposure else torch.ones(linear.shape[0], 1, 1, 1, device=linear.device)
        encoded = log_encode(linear * gain)
        thumb = F.interpolate(encoded, size=(self.thumb, self.thumb), mode="bilinear", align_corners=False, antialias=True)
        out = self.predictor(thumb)
        weights = out[:, : self.n_luts]
        if self.exposure:
            gain = gain * torch.exp2(MAX_EV * torch.tanh(out[:, self.n_luts]).view(-1, 1, 1, 1))
        lut = torch.einsum("nk,kcdhw->ncdhw", weights, self.basis)
        return lut, weights, gain

    def fused_lut(self, linear):
        lut, weights, _ = self.grade_params(linear)
        return lut, weights

    def forward(self, linear, full=None, crop_box=None):
        lut, weights, gain = self.grade_params(linear)
        source = linear if full is None else full
        return shoulder(apply_lut(lut, log_encode(source * gain))), lut, weights
