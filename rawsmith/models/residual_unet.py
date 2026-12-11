import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_RESIDUAL = 0.15


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(0.2))


class ResidualUNet(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        w = width
        self.down = nn.ModuleList([_block(3, w), _block(w, w * 2), _block(w * 2, w * 4)])
        self.mid = _block(w * 4, w * 8)
        self.up = nn.ModuleList([_block(w * 8 + w * 4, w * 4), _block(w * 4 + w * 2, w * 2), _block(w * 2 + w, w)])
        self.out = nn.Conv2d(w, 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        skips, h = [], x
        for block in self.down:
            h = block(h)
            skips.append(h)
            h = F.avg_pool2d(h, 2)
        h = self.mid(h)
        for block, skip in zip(self.up, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(torch.cat([h, skip], 1))
        return torch.tanh(self.out(h)) * MAX_RESIDUAL


def apply_residual(model, crop, skin_mask, strength, device, size=512):
    h, w = crop.shape[:2]
    x = torch.from_numpy(crop).permute(2, 0, 1)[None].float().to(device)
    x_in = F.interpolate(x, size=(size, size), mode="area")
    with torch.no_grad():
        residual = F.interpolate(model(x_in), size=(h, w), mode="bilinear", align_corners=False)
    delta = residual[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(crop + strength * skin_mask[..., None] * delta, 0, 1)
