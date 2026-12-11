import json
from pathlib import Path

import cv2
import numpy as np
import torch
import typer

from rawsmith.models.registry import load_checkpoint
from rawsmith.training.losses import delta_e_2000

app = typer.Typer(add_completion=False)


def load_pair(dataset, name):
    lin = cv2.cvtColor(cv2.imread(str(dataset / "input" / f"{name}.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    tgt = cv2.cvtColor(cv2.imread(str(dataset / "target" / f"{name}.png")), cv2.COLOR_BGR2RGB)
    lin_t = torch.from_numpy(lin.astype(np.float32) / 65535).permute(2, 0, 1).half()
    tgt_t = torch.from_numpy(tgt).permute(2, 0, 1).half() / 255
    return lin_t, tgt_t


def load_split(dataset, split):
    dataset = Path(dataset)
    names = json.loads((dataset / "splits.json").read_text())[split]
    return [load_pair(dataset, n) for n in names]


def to_lab_np(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb.astype(np.float32)), cv2.COLOR_RGB2LAB)


@torch.no_grad()
def predict(model, lin, dev):
    model.eval()
    x = lin[None].float().to(dev)
    pred, _, _ = model(x)
    return pred[0].permute(1, 2, 0).float().cpu().numpy()


@torch.no_grad()
def evaluate(model, pairs, dev):
    des, psnrs = [], []
    for lin, tgt in pairs:
        pred = predict(model, lin, dev)
        target = tgt.permute(1, 2, 0).float().numpy()
        des.append(float(delta_e_2000(to_lab_np(pred)[::2, ::2], to_lab_np(target)[::2, ::2]).mean()))
        psnrs.append(float(10 * np.log10(1 / np.mean((pred - target) ** 2))))
    model.train()
    return {"delta_e00": round(float(np.mean(des)), 3), "psnr": round(float(np.mean(psnrs)), 2)}


def contact_sheet(model, dataset, names, dev, out_path, cell=360):
    rows = []
    for name in names:
        lin, tgt = load_pair(dataset, name)
        pred = predict(model, lin, dev)
        neutral = lin.permute(1, 2, 0).float().numpy()
        neutral = np.clip(neutral / max(np.percentile(neutral, 99), 1e-3), 0, 1) ** (1 / 2.2)
        target = tgt.permute(1, 2, 0).float().numpy()
        tiles = [cv2.resize(t, (cell * t.shape[1] // t.shape[0], cell)) for t in (neutral, pred, target)]
        rows.append(np.hstack(tiles))
    width = max(r.shape[1] for r in rows)
    sheet = np.vstack([np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0))) for r in rows])
    cv2.imwrite(str(out_path), cv2.cvtColor((sheet * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


@app.command()
def main(dataset: Path, checkpoint: Path, split: str = "test", sheet: Path = None, sheet_count: int = 12):
    dev = torch.device("mps")
    model, _ = load_checkpoint(checkpoint, dev)
    pairs = load_split(dataset, split)
    print(json.dumps({"split": split, "count": len(pairs), **evaluate(model, pairs, dev)}))
    if sheet:
        names = json.loads((Path(dataset) / "splits.json").read_text())[split]
        step = max(1, len(names) // sheet_count)
        contact_sheet(model, Path(dataset), names[::step][:sheet_count], dev, sheet)
        print(f"contact sheet: {sheet}")


if __name__ == "__main__":
    app()
