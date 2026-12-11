import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import typer
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import cv2

from rawsmith.models.local_grade import expand_state_to_regions
from rawsmith.models.registry import build_model
from rawsmith.training.evaluate import evaluate, load_pair, load_split
from rawsmith.training.losses import TotalLoss

app = typer.Typer(add_completion=False)


def load_region_maps(dataset, name, height, width):
    """Sky and person maps (2,H,W) in [0,1], stored as the red and green channels of dataset/regions/<name>.png."""
    bgr = cv2.imread(str(Path(dataset) / "regions" / f"{name}.png"))
    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(np.stack([bgr[..., 2], bgr[..., 1]]).astype(np.float32) / 255)


class CropPairs(Dataset):
    def __init__(self, dataset, names, size, mood_labels=None, regions=False):
        self.dataset, self.names, self.size = Path(dataset), names, size
        self.mood_labels = mood_labels or {}
        self.regions = regions

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        lin, tgt = load_pair(self.dataset, self.names[i])
        h, w = lin.shape[1:]
        y, x = random.randint(0, h - self.size), random.randint(0, w - self.size)
        maps = load_region_maps(self.dataset, self.names[i], h, w) if self.regions else torch.zeros(2, h, w)
        if random.random() < 0.5:
            lin, tgt, maps = lin.flip(-1), tgt.flip(-1), maps.flip(-1)
        thumb = torch.nn.functional.interpolate(lin[None].float(), size=(256, 256), mode="area")[0]
        thumb_maps = torch.nn.functional.interpolate(maps[None], size=(256, 256), mode="area")[0]
        crop = (slice(None), slice(y, y + self.size), slice(x, x + self.size))
        box = torch.tensor([y / h, x / w, (y + self.size) / h, (x + self.size) / w])
        return thumb, lin[crop].float(), tgt[crop].float(), box, self.mood_labels.get(self.names[i], -1), thumb_maps, maps[crop]


def shoot_of(name):
    return re.sub(r"_DSC.*", "", name)


def favourite_sampler(names, favourites, favourite_weight, shoot_weight):
    picked = set(favourites.read_text().split())
    shoots = {shoot_of(n) for n in picked}
    weights = [favourite_weight if n in picked else shoot_weight if shoot_of(n) in shoots else 1.0 for n in names]
    print(f"favourites in train {sum(n in picked for n in names)}  from {len(shoots)} shoots", flush=True)
    return WeightedRandomSampler(weights, num_samples=len(names), replacement=True)


def batches(loader):
    while True:
        yield from loader


@app.command()
def main(
    dataset: Path,
    out: Path,
    epochs: int = 150,
    batch: int = 16,
    crop: int = 384,
    lr: float = 1e-4,
    n_luts: int = 3,
    steps_per_epoch: int = 50,
    init: Path = None,
    arch: str = "lut",
    workers: int = 8,
    exposure: bool = False,
    look_weight: float = 0.0,
    auto_exposure: bool = True,
    init_lut: Path = None,
    favourites: Path = None,
    favourite_weight: float = 6.0,
    shoot_weight: float = 2.0,
    moods: Path = None,
    mood_weight: float = 0.05,
    mood_lr_scale: float = 10.0,
    regions: bool = False,
):
    dev = torch.device("mps")
    out.mkdir(parents=True, exist_ok=True)
    train_names = json.loads((Path(dataset) / "splits.json").read_text())["train"]
    mood_file = json.loads(moods.read_text()) if moods else None
    mood_labels = mood_file["labels"] if mood_file else None
    mood_names = mood_file["names"] if mood_file else []
    sampler = favourite_sampler(train_names, favourites, favourite_weight, shoot_weight) if favourites else None
    loader = DataLoader(CropPairs(dataset, train_names, crop, mood_labels, regions), batch_size=batch, shuffle=sampler is None, sampler=sampler, drop_last=True, num_workers=workers, persistent_workers=True, prefetch_factor=4)
    stream = batches(loader)
    val = load_split(dataset, "val")
    print(f"train {len(train_names)}  val {len(val)}", flush=True)
    model = build_model(arch, n_luts, exposure, auto_exposure, len(mood_names), regions).to(dev)
    if init:
        init_ckpt = torch.load(init, map_location="cpu")
        state = expand_state_to_regions(init_ckpt["state"]) if regions and not init_ckpt.get("regions") else init_ckpt["state"]
        result = model.load_state_dict(state, strict=not mood_names)
        if mood_names:
            assert not result.unexpected_keys, result.unexpected_keys
            print(f"new mood params: {result.missing_keys}", flush=True)
    mood_loss = None
    if mood_names:
        counts = np.bincount([mood_labels[n] for n in train_names], minlength=len(mood_names))
        mood_loss = torch.nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=dev))
    if init_lut:
        model.lut.load_state_dict(torch.load(init_lut, map_location="cpu")["state"])
    loss_fn = TotalLoss(look=look_weight)
    mood_params = [p for n, p in model.named_parameters() if n.startswith(("mood_luts", "grid_net.mood_"))]
    other_params = [p for n, p in model.named_parameters() if not n.startswith(("mood_luts", "grid_net.mood_"))]
    opt = torch.optim.AdamW([{"params": other_params}, {"params": mood_params, "lr": lr * mood_lr_scale, "weight_decay": 0.0}], lr=lr, weight_decay=1e-4)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total_steps)))
    best, history = float("inf"), []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running = []
        for _ in range(steps_per_epoch):
            full_in, crop_in, crop_tgt, box, mood, thumb_maps, crop_maps = next(stream)
            full_in, crop_in, crop_tgt = full_in.to(dev), crop_in.to(dev), crop_tgt.to(dev)
            region_args = {"maps": thumb_maps.to(dev), "crop_maps": crop_maps.to(dev)} if regions else {}
            if mood_loss is not None:
                mood = mood.to(dev)
                pred, lut, logits = model(full_in, full=crop_in, crop_box=box, mood=mood, **region_args)
                loss, parts = loss_fn(pred, crop_tgt, model.basis, lut)
                loss = loss + mood_weight * mood_loss(logits, mood)
            else:
                pred, lut, _ = model(full_in, full=crop_in, crop_box=box)
                loss, parts = loss_fn(pred, crop_tgt, model.basis, lut)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running.append(loss.item())
        if epoch % 5 == 0 or epoch == epochs:
            metrics = evaluate(model, val, dev)
            row = {"epoch": epoch, "loss": float(np.mean(running)), **metrics, "minutes": round((time.time() - start) / 60, 1)}
            history.append(row)
            print(json.dumps(row), flush=True)
            checkpoint = {"state": model.state_dict(), "arch": arch, "n_luts": n_luts, "exposure": exposure, "auto_exposure": auto_exposure, "moods": mood_names, "regions": regions, "epoch": epoch, "metrics": metrics}
            torch.save(checkpoint, out / "last.pt")
            if metrics["delta_e00"] < best:
                best = metrics["delta_e00"]
                torch.save(checkpoint, out / "best.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"best val delta_e00 {best:.2f}")


if __name__ == "__main__":
    app()
