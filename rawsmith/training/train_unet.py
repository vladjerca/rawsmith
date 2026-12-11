import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import typer
from torch.utils.data import DataLoader, Dataset

from rawsmith.models.residual_unet import ResidualUNet
from rawsmith.training.losses import lab_l1

app = typer.Typer(add_completion=False)


def _read(path, gray=False):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    img = img if gray else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img.astype(np.float32) / 255)


class FaceCrops(Dataset):
    def __init__(self, root, names, augment):
        self.root, self.names, self.augment = Path(root), names, augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        graded = _read(self.root / "graded" / f"{n}.png").permute(2, 0, 1)
        target = _read(self.root / "target" / f"{n}.png").permute(2, 0, 1)
        skin = _read(self.root / "skin" / f"{n}.png", gray=True)[None]
        if self.augment and random.random() < 0.5:
            graded, target, skin = graded.flip(-1), target.flip(-1), skin.flip(-1)
        return graded, target, skin


def masked_loss(model, graded, target, skin):
    pred = (graded + model(graded) * skin).clamp(0, 1)
    return lab_l1(pred * skin, target * skin) / skin.mean().clamp(min=1e-3), pred


@app.command()
def main(crops: Path, out: Path, epochs: int = 60, batch: int = 8, lr: float = 1e-4):
    dev = torch.device("mps")
    out.mkdir(parents=True, exist_ok=True)
    splits = json.loads((crops / "splits.json").read_text())
    train = DataLoader(FaceCrops(crops, splits["train"], True), batch_size=batch, shuffle=True, num_workers=4, drop_last=True)
    val = DataLoader(FaceCrops(crops, splits["val"], False), batch_size=batch, num_workers=2)
    model = ResidualUNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for graded, target, skin in train:
            loss, _ = masked_loss(model, graded.to(dev), target.to(dev), skin.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            losses = [masked_loss(model, g.to(dev), t.to(dev), s.to(dev))[0].item() for g, t, s in val]
            identity = [masked_loss(lambda x: torch.zeros_like(x), g.to(dev), t.to(dev), s.to(dev))[0].item() for g, t, s in val]
        row = {"epoch": epoch, "val_skin_lab_l1": round(float(np.mean(losses)), 4), "no_retouch": round(float(np.mean(identity)), 4)}
        print(json.dumps(row), flush=True)
        if row["val_skin_lab_l1"] < best:
            best = row["val_skin_lab_l1"]
            torch.save({"state": model.state_dict(), "epoch": epoch, **row}, out / "best.pt")


if __name__ == "__main__":
    app()
