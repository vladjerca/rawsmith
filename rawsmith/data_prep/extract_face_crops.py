import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from rawsmith.data_prep.align_and_filter import estimate_transform, warp_to_target
from rawsmith.data_prep.pair_matcher import load_pairs
from rawsmith.data_prep.raw_decoder import decode_linear16, decode_preview
from rawsmith.models.face_parsing import FaceParser
from rawsmith.pipeline.engine import Grader

CROP = 512


def square_crop(img, cx, cy, side):
    h, w = img.shape[:2]
    half = side // 2
    x0, y0 = int(np.clip(cx - half, 0, max(0, w - side))), int(np.clip(cy - half, 0, max(0, h - side)))
    return img[y0 : y0 + side, x0 : x0 + side]


def main(pairs_csv, pairs_dir, dataset_dir, checkpoint, out_dir):
    out = Path(out_dir)
    for sub in ("graded", "target", "skin"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    splits = json.loads((Path(dataset_dir) / "splits.json").read_text())
    split_of = {name: split for split, names in splits.items() for name in names}
    grader = Grader(checkpoint, torch.device("mps"))
    parser = FaceParser()
    index = {"train": [], "val": [], "test": []}
    for pair in load_pairs(pairs_csv, pairs_dir):
        if pair["name"] not in split_of:
            continue
        target = cv2.cvtColor(cv2.imread(pair["target"]), cv2.COLOR_BGR2RGB)
        faces = parser.parse(target)
        if not faces:
            continue
        matrix, _ = estimate_transform(decode_preview(pair["raw"]), target)
        if matrix is None:
            continue
        linear16 = warp_to_target(decode_linear16(pair["raw"], half_size=True), matrix, target.shape)
        graded = grader(linear16)
        for i, masks in enumerate(faces):
            x0, y0, x1, y1 = masks.box
            side = min(max(x1 - x0, y1 - y0), *target.shape[:2])
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            skin_full = np.zeros(target.shape[:2], np.float32)
            skin_full[y0:y1, x0:x1] = masks.skin
            name = f"{pair['name']}_{i}"
            for sub, img in (("graded", (graded * 255).astype(np.uint8)), ("target", target), ("skin", (skin_full * 255).astype(np.uint8))):
                tile = cv2.resize(square_crop(img, cx, cy, side), (CROP, CROP), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out / sub / f"{name}.png"), cv2.cvtColor(tile, cv2.COLOR_RGB2BGR) if tile.ndim == 3 else tile)
            index[split_of[pair["name"]]].append(name)
    (out / "splits.json").write_text(json.dumps(index, indent=1))
    print({k: len(v) for k, v in index.items()})


if __name__ == "__main__":
    main(*sys.argv[1:6])
