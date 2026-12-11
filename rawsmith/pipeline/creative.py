from pathlib import Path

import cv2
import numpy as np
import torch

from rawsmith.models.adaptive_lut import apply_lut

LOOKS_DIR = Path(__file__).resolve().parents[2] / "configs/looks"
USER_LOOKS_DIR = Path.home() / "Documents/Photo Engine/looks"
CUBE_SIZE = 33


def read_cube(path):
    """Reads a .cube 3D LUT into a (3,S,S,S) tensor indexed [b,g,r], the layout apply_lut expects."""
    size, rows = None, []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "LUT_3D_SIZE":
            size = int(parts[1])
        elif parts[0][0].isdigit() or parts[0][0] in "-.":
            rows.append([float(v) for v in parts[:3]])
    table = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3)
    return torch.from_numpy(table).permute(3, 0, 1, 2).contiguous()


def write_cube(path, transform, size=CUBE_SIZE, title=""):
    """Writes transform (an (N,3) display-RGB -> (N,3) function) as a .cube with red varying fastest."""
    axis = np.linspace(0, 1, size, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    rgb = np.stack([r, g, b], -1).reshape(-1, 3)
    out = np.clip(transform(rgb), 0, 1)
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}"] + [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in out]
    Path(path).write_text("\n".join(lines) + "\n")


def find_look(name):
    for folder in (USER_LOOKS_DIR, LOOKS_DIR):
        path = folder / f"{name}.cube"
        if path.exists():
            return path
    available = sorted({p.stem for d in (USER_LOOKS_DIR, LOOKS_DIR) if d.exists() for p in d.glob("*.cube")})
    raise ValueError(f"unknown creative look {name!r}; available: {', '.join(available) or 'none'}")


class CreativeLook:
    """Applies a .cube look to a graded display-RGB image, eased off on people so skin keeps its tone."""

    def __init__(self, name, strength, device, skin_protect=0.5):
        self.table = read_cube(find_look(name))[None].to(device)
        self.strength, self.skin_protect, self.device = strength, skin_protect, device

    @torch.no_grad()
    def __call__(self, rgb, person=None):
        image = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32)).permute(2, 0, 1)[None].to(self.device)
        looked = apply_lut(self.table, image.clamp(0, 1))
        amount = torch.full_like(image[:, :1], self.strength)
        if person is not None:
            amount = amount * (1 - self.skin_protect * person.to(self.device))
        return (image + amount * (looked - image))[0].permute(1, 2, 0).cpu().numpy()


def lab_of(rgb):
    return cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def rgb_of(lab):
    return cv2.cvtColor(lab.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(-1, 3)
