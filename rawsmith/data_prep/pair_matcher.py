import csv
import re
from pathlib import Path


def pair_name(shoot, edit_path):
    slug = re.sub(r"[^A-Za-z0-9]+", "-", shoot).strip("-")
    return f"{slug}_{Path(edit_path).stem}"


def load_pairs(pairs_csv, pairs_dir):
    built = {p.stem for p in (Path(pairs_dir) / "output").glob("*.jpg")}
    pairs = []
    for row in csv.DictReader(open(pairs_csv)):
        name = pair_name(row["shoot"], row["edit"])
        if name in built:
            pairs.append({"name": name, "raw": row["raw"], "shoot": row["shoot"], "target": str(Path(pairs_dir) / "output" / f"{name}.jpg")})
    return pairs
