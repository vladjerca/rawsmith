import numpy as np
import torch
from pytorch_msssim import ms_ssim

_RGB_TO_XYZ = torch.tensor([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])


def srgb_to_lab(rgb):
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb.clamp(min=0) + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum("ij,njhw->nihw", _RGB_TO_XYZ.to(rgb), lin) / _WHITE.to(rgb).view(1, 3, 1, 1)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-6) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def lab_l1(pred, target):
    return (srgb_to_lab(pred) - srgb_to_lab(target)).abs().mean() / 100


def struct_loss(pred, target):
    return 1 - ms_ssim(pred, target, data_range=1.0, size_average=True)


def lut_tv(basis):
    dr = basis[..., :, :, 1:] - basis[..., :, :, :-1]
    dg = basis[..., :, 1:, :] - basis[..., :, :-1, :]
    db = basis[..., 1:, :, :] - basis[..., :-1, :, :]
    return (dr**2).mean() + (dg**2).mean() + (db**2).mean()


def lut_monotonicity(lut):
    r = lut[:, 0, :, :, 1:] - lut[:, 0, :, :, :-1]
    g = lut[:, 1, :, 1:, :] - lut[:, 1, :, :-1, :]
    b = lut[:, 2, 1:, :, :] - lut[:, 2, :-1, :, :]
    return torch.relu(-r).mean() + torch.relu(-g).mean() + torch.relu(-b).mean()


def look_loss(pred, target):
    """Per-image gap in colour strength (mean Lab chroma) and tonal contrast (std of L)."""
    lp, lt = srgb_to_lab(pred), srgb_to_lab(target)
    chroma_p = torch.hypot(lp[:, 1], lp[:, 2]).flatten(1).mean(1)
    chroma_t = torch.hypot(lt[:, 1], lt[:, 2]).flatten(1).mean(1)
    contrast_p, contrast_t = lp[:, 0].flatten(1).std(1), lt[:, 0].flatten(1).std(1)
    return ((chroma_p - chroma_t).abs() + (contrast_p - contrast_t).abs()).mean() / 100


class TotalLoss:
    def __init__(self, struct=0.1, tv=1e-4, mono=10.0, look=0.0):
        self.w_struct, self.w_tv, self.w_mono, self.w_look = struct, tv, mono, look

    def __call__(self, pred, target, basis, lut):
        parts = {
            "pixel": lab_l1(pred, target),
            "struct": struct_loss(pred, target),
            "tv": lut_tv(basis),
            "mono": lut_monotonicity(lut),
            "look": look_loss(pred, target) if self.w_look else pred.new_zeros(()),
        }
        total = parts["pixel"] + self.w_struct * parts["struct"] + self.w_tv * parts["tv"] + self.w_mono * parts["mono"] + self.w_look * parts["look"]
        return total, parts


def delta_e_2000(lab1, lab2):
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    c_bar = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(c_bar**7 / (c_bar**7 + 25.0**7)))
    a1p, a2p = a1 * (1 + g), a2 * (1 + g)
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, c2p - c1p
    dh = h2p - h1p
    dh = np.where(c1p * c2p == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    dHp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))
    Lp_bar, Cp_bar = (L1 + L2) / 2, (c1p + c2p) / 2
    hsum = h1p + h2p
    hp_bar = np.where(c1p * c2p == 0, hsum, np.where(np.abs(h1p - h2p) > 180, np.where(hsum < 360, hsum + 360, hsum - 360) / 2, hsum / 2))
    t = 1 - 0.17 * np.cos(np.radians(hp_bar - 30)) + 0.24 * np.cos(np.radians(2 * hp_bar)) + 0.32 * np.cos(np.radians(3 * hp_bar + 6)) - 0.20 * np.cos(np.radians(4 * hp_bar - 63))
    d_theta = 30 * np.exp(-(((hp_bar - 275) / 25) ** 2))
    rc = 2 * np.sqrt(Cp_bar**7 / (Cp_bar**7 + 25.0**7))
    sl = 1 + 0.015 * (Lp_bar - 50) ** 2 / np.sqrt(20 + (Lp_bar - 50) ** 2)
    sc, sh = 1 + 0.045 * Cp_bar, 1 + 0.015 * Cp_bar * t
    rt = -np.sin(np.radians(2 * d_theta)) * rc
    return np.sqrt((dLp / sl) ** 2 + (dCp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dCp / sc) * (dHp / sh))
