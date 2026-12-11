import json
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from rawsmith.data_prep.align_and_filter import MAX_ASPECT_DELTA, aspect_delta, estimate_transform, warp_to_target
from rawsmith.data_prep.pair_matcher import load_pairs
from rawsmith.data_prep.raw_decoder import decode_linear, decode_preview

SHORT_EDGE = 768
SPLIT = (0.85, 0.10, 0.05)


def resize_short(img, short):
    h, w = img.shape[:2]
    s = short / min(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def prepare(job):
    pair, out = job
    in_path, tgt_path = out / "input" / f"{pair['name']}.png", out / "target" / f"{pair['name']}.png"
    if in_path.exists() and tgt_path.exists():
        return pair["name"], "exists"
    target = cv2.cvtColor(cv2.imread(pair["target"]), cv2.COLOR_BGR2RGB)
    preview = decode_preview(pair["raw"])
    if aspect_delta(preview.shape, target.shape) > MAX_ASPECT_DELTA:
        return pair["name"], "rejected aspect ratio"
    matrix, note = estimate_transform(preview, target)
    if matrix is None:
        return pair["name"], f"rejected {note}"
    linear = warp_to_target(decode_linear(pair["raw"], half_size=True), matrix, target.shape)
    linear16 = (np.clip(resize_short(linear, SHORT_EDGE), 0, 1) * 65535 + 0.5).astype(np.uint16)
    cv2.imwrite(str(in_path), cv2.cvtColor(linear16, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(tgt_path), cv2.cvtColor(resize_short(target, SHORT_EDGE), cv2.COLOR_RGB2BGR))
    return pair["name"], "ok"


def split_by_shoot(pairs, seed=7):
    shoots = defaultdict(list)
    for p in pairs:
        shoots[p["shoot"]].append(p["name"])
    order = sorted(shoots)
    random.Random(seed).shuffle(order)
    total, splits, acc = len(pairs), {"train": [], "val": [], "test": []}, 0
    for shoot in order:
        frac = acc / total
        bucket = "test" if frac < SPLIT[2] else "val" if frac < SPLIT[2] + SPLIT[1] else "train"
        splits[bucket].extend(shoots[shoot])
        acc += len(shoots[shoot])
    return splits


def main(pairs_csv, pairs_dir, out_dir):
    out = Path(out_dir)
    (out / "input").mkdir(parents=True, exist_ok=True)
    (out / "target").mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(pairs_csv, pairs_dir)
    results = []
    with Pool(12) as pool:
        for n, res in enumerate(pool.imap_unordered(prepare, [(p, out) for p in pairs]), 1):
            results.append(res)
            if n % 50 == 0:
                print(f"{n}/{len(pairs)}", flush=True)
    ok = {name for name, r in results if r in ("ok", "exists")}
    splits = split_by_shoot([p for p in pairs if p["name"] in ok])
    (out / "splits.json").write_text(json.dumps(splits, indent=1))
    print(f"prepared {len(ok)} of {len(pairs)}; " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()))
    for name, r in sorted(results):
        if r not in ("ok", "exists"):
            print(name, r)


if __name__ == "__main__":
    main(*sys.argv[1:4])
