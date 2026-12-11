import json
import random
import sys
import tempfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from rawsmith.data_prep.align_and_filter import MAX_ASPECT_DELTA, aspect_delta, estimate_transform, warp_to_target
from rawsmith.data_prep.build_dataset import SHORT_EDGE, resize_short
from rawsmith.data_prep.raw_decoder import decode_linear, decode_preview

BASE = "https://data.csail.mit.edu/graphics/fivek"
LISTS = ("legal/filesAdobe.txt", "legal/filesAdobeMIT.txt")
EXPERT = "c"
VAL_FRACTION = 0.05

PROPHOTO_TO_XYZ_D50 = np.array([[0.7977, 0.1352, 0.0313], [0.2880, 0.7119, 0.0001], [0.0, 0.0, 0.8249]])
BRADFORD_D50_TO_D65 = np.array([[0.9555, -0.0230, 0.0632], [-0.0283, 1.0099, 0.0210], [0.0123, -0.0205, 1.3299]])
XYZ_D65_TO_SRGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
PROPHOTO_TO_SRGB = XYZ_D65_TO_SRGB @ BRADFORD_D50_TO_D65 @ PROPHOTO_TO_XYZ_D50


def prophoto16_to_srgb8(rgb16):
    lin = (rgb16.astype(np.float32) / 65535) ** 1.8
    srgb = np.clip(lin @ PROPHOTO_TO_SRGB.T.astype(np.float32), 0, 1)
    srgb = np.where(srgb <= 0.0031308, srgb * 12.92, 1.055 * srgb ** (1 / 2.4) - 0.055)
    return (srgb * 255 + 0.5).astype(np.uint8)


def names():
    out = []
    for listing in LISTS:
        with urllib.request.urlopen(f"{BASE}/{listing}") as resp:
            out += [line.strip() for line in resp.read().decode().splitlines() if line.strip()]
    return sorted(out)


def fetch(url, dest):
    with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)


def prepare(job):
    name, out = job
    in_path, tgt_path = out / "input" / f"fivek_{name}.png", out / "target" / f"fivek_{name}.png"
    if in_path.exists() and tgt_path.exists():
        return name, "exists"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        dng, tif = Path(tmp) / "a.dng", Path(tmp) / "a.tif"
        try:
            fetch(f"{BASE}/img/dng/{name}.dng", dng)
            fetch(f"{BASE}/img/tiff16_{EXPERT}/{name}.tif", tif)
            target = prophoto16_to_srgb8(cv2.cvtColor(cv2.imread(str(tif), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB))
            preview = decode_preview(dng)
            if aspect_delta(preview.shape, target.shape) > MAX_ASPECT_DELTA:
                return name, "rejected aspect ratio"
            matrix, note = estimate_transform(preview, target)
            if matrix is None:
                return name, f"rejected {note}"
            linear = warp_to_target(decode_linear(dng, half_size=True), matrix, target.shape)
        except Exception as e:
            return name, f"error {type(e).__name__}: {e}"
    linear16 = (np.clip(resize_short(linear, SHORT_EDGE), 0, 1) * 65535 + 0.5).astype(np.uint16)
    cv2.imwrite(str(in_path), cv2.cvtColor(linear16, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(tgt_path), cv2.cvtColor(resize_short(target, SHORT_EDGE), cv2.COLOR_RGB2BGR))
    return name, "ok"


def main(out_dir, workers=8):
    out = Path(out_dir)
    (out / "input").mkdir(parents=True, exist_ok=True)
    (out / "target").mkdir(parents=True, exist_ok=True)
    all_names = names()
    results = []
    with Pool(int(workers)) as pool:
        for n, res in enumerate(pool.imap_unordered(prepare, [(nm, out) for nm in all_names]), 1):
            results.append(res)
            if n % 50 == 0:
                ok = sum(r in ("ok", "exists") for _, r in results)
                print(f"{n}/{len(all_names)} ok {ok}", flush=True)
    ok = sorted(f"fivek_{nm}" for nm, r in results if r in ("ok", "exists"))
    random.Random(7).shuffle(ok)
    cut = int(len(ok) * VAL_FRACTION)
    (out / "splits.json").write_text(json.dumps({"train": ok[cut:], "val": ok[:cut], "test": []}, indent=1))
    print(f"prepared {len(ok)} of {len(all_names)}")
    for nm, r in sorted(results):
        if r not in ("ok", "exists"):
            print(nm, r)


if __name__ == "__main__":
    main(*sys.argv[1:])
