import torch
import torch.nn as nn
import torch.nn.functional as F

from rawsmith.models.adaptive_lut import AdaptiveLUT, apply_lut, log_encode

GRID_XY = 16
GRID_LUMA = 8


def apply_bilateral_grid(grid, image):
    """grid: (N,3,L,GY,GX) per-cell gains; image: (N,3,H,W) graded output in [0,1]."""
    n, _, h, w = image.shape
    luma = (0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2]) * 2 - 1
    ys = torch.linspace(-1, 1, h, device=image.device).view(1, h, 1).expand(n, h, w)
    xs = torch.linspace(-1, 1, w, device=image.device).view(1, 1, w).expand(n, h, w)
    coords = torch.stack([xs, ys, luma], dim=-1).unsqueeze(1)
    gains = F.grid_sample(grid, coords, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2)
    return (image * torch.exp(gains)).clamp(0, 1)


class SpatialLUT(nn.Module):
    def __init__(self, n_luts=3, size=33, thumb=256):
        super().__init__()
        self.lut = AdaptiveLUT(n_luts=n_luts, size=size, thumb=thumb)
        ch = 64
        self.grid_head = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 3, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, ch, 3, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(ch, ch, 3, 1, 1), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(GRID_XY),
            nn.Conv2d(ch, 3 * GRID_LUMA, 1),
        )
        nn.init.zeros_(self.grid_head[-1].weight)
        nn.init.zeros_(self.grid_head[-1].bias)

    @property
    def basis(self):
        return self.lut.basis

    def fused(self, linear):
        lut, weights = self.lut.fused_lut(linear)
        thumb = F.interpolate(log_encode(linear), size=(self.lut.thumb, self.lut.thumb), mode="bilinear", antialias=True)
        n = linear.shape[0]
        grid = self.grid_head(thumb).view(n, 3, GRID_LUMA, GRID_XY, GRID_XY)
        return lut, grid, weights

    def forward(self, linear, full=None, crop_box=None):
        lut, grid, weights = self.fused(linear)
        source = linear if full is None else full
        graded = apply_lut(lut, log_encode(source)).clamp(0, 1)
        if crop_box is not None:
            grid = crop_grid(grid, crop_box)
        return apply_bilateral_grid(grid, graded), lut, weights


def crop_grid(grid, boxes):
    """Resample each image's grid to the crop window; boxes: (N,4) as y0,x0,y1,x1 fractions."""
    n, c, l, gy, gx = grid.shape
    out = []
    for i in range(n):
        y0, x0, y1, x1 = boxes[i].tolist()
        ys = torch.linspace(y0 * 2 - 1, y1 * 2 - 1, gy, device=grid.device)
        xs = torch.linspace(x0 * 2 - 1, x1 * 2 - 1, gx, device=grid.device)
        zs = torch.linspace(-1, 1, l, device=grid.device)
        z, y, x = torch.meshgrid(zs, ys, xs, indexing="ij")
        coords = torch.stack([x, y, z], -1)[None]
        out.append(F.grid_sample(grid[i : i + 1], coords, mode="bilinear", align_corners=True))
    return torch.cat(out)
