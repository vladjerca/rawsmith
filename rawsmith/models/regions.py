from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WEIGHTS = Path(__file__).resolve().parents[2] / "weights/segformer_b2_ade"
SKY, PERSON = 2, 12
SEG_SIDE = 512
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def neutral_view(linear):
    """Exposure-normalised sRGB-like view of a linear (N,3,H,W) image, for the segmenter."""
    luma = linear.mean(1, keepdim=True).flatten(2).median(2).values.clamp(min=1e-4)[..., None]
    return (linear / luma * 0.18).clamp(0, 1) ** (1 / 2.2)


class RegionSegmenter:
    """Soft sky and person maps (N,2,h,w) from SegFormer-B2 trained on ADE20K."""

    def __init__(self, device):
        from transformers import SegformerForSemanticSegmentation

        self.model = SegformerForSemanticSegmentation.from_pretrained(WEIGHTS, local_files_only=True).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, linear):
        n, _, h, w = linear.shape
        scale = SEG_SIDE / max(h, w)
        size = (max(32, round(h * scale / 32) * 32), max(32, round(w * scale / 32) * 32))
        view = F.interpolate(neutral_view(linear.float()), size=size, mode="bilinear", antialias=True, align_corners=False)
        view = view.to(self.device)
        logits = self.model(pixel_values=(view - IMAGENET_MEAN.to(self.device)) / IMAGENET_STD.to(self.device)).logits
        probs = logits.float().softmax(1)[:, [SKY, PERSON]]
        return F.interpolate(probs, size=size, mode="bilinear", align_corners=False).cpu()


def regions_to_weights(maps):
    """(N,2,H,W) sky/person maps -> (N,3,H,W) blend weights for background, sky, person."""
    sky, person = maps[:, :1], maps[:, 1:2]
    return torch.cat([(1 - sky - person).clamp(min=0), sky, person], 1)
