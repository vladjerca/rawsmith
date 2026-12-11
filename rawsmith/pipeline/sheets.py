import io
from pathlib import Path

import numpy as np
import rawpy
from PIL import Image, ImageOps

from rawsmith.pipeline.engine import find_raws

CELL = 360


def _raw_preview(path):
    with rawpy.imread(str(path)) as raw:
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                return ImageOps.exif_transpose(Image.open(io.BytesIO(thumb.data))).convert("RGB")
        except rawpy.LibRawError:
            pass
        return Image.fromarray(raw.postprocess(use_camera_wb=True, half_size=True))


def _fit(img):
    img = img.copy()
    img.thumbnail((CELL * 2, CELL))
    return img


def side_by_side_sheet(input_dir, output_dir, limit=24):
    rows = []
    for raw in find_raws(input_dir)[:limit]:
        jpg = Path(output_dir) / raw.relative_to(input_dir).with_suffix(".jpg")
        if jpg.exists():
            rows.append((_fit(_raw_preview(raw)), _fit(Image.open(jpg))))
    width = max(a.width + b.width for a, b in rows) + 8
    sheet = Image.new("RGB", (width, sum(max(a.height, b.height) + 4 for a, b in rows)), "#111")
    y = 0
    for a, b in rows:
        sheet.paste(a, (0, y))
        sheet.paste(b, (a.width + 8, y))
        y += max(a.height, b.height) + 4
    path = Path(output_dir) / "contact-sheet.jpg"
    sheet.save(path, quality=88)
    return path
