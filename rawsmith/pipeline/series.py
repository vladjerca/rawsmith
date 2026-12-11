import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from exiftool import ExifToolHelper

SERIES_GAP_S = 90
SERIES_LIGHT_JUMP_EV = 1.5
SERIES_MAX_SHIFT_EV = 1.0


@dataclass
class Shot:
    path: str
    time: float
    camera_ev: float
    scene_level: float = 0.0
    gain: float = 1.0
    brightness: float = 0.0


def read_shots(paths):
    """Capture time and camera exposure value (EV100: brighter light needs a higher value) for each RAW."""
    tags = ["DateTimeOriginal", "SubSecTimeOriginal", "ExposureTime", "FNumber", "ISO"]
    with ExifToolHelper() as tool:
        meta = tool.get_tags([str(p) for p in paths], tags, params=["-n"])
    shots = []
    for path, m in zip(paths, meta):
        try:
            stamp = datetime.strptime(str(m["EXIF:DateTimeOriginal"]), "%Y:%m:%d %H:%M:%S").timestamp()
            stamp += float(f"0.{m.get('EXIF:SubSecTimeOriginal', 0)}")
            ev = math.log2(float(m["EXIF:FNumber"]) ** 2 / float(m["EXIF:ExposureTime"])) - math.log2(float(m["EXIF:ISO"]) / 100)
        except (KeyError, ValueError, ZeroDivisionError):
            continue
        shots.append(Shot(str(path), stamp, ev))
    return shots


def group_series(shots):
    """Consecutive shots belong together while the gap stays under SERIES_GAP_S and the scene's light level (camera
    exposure plus how bright the RAW came out) stays within SERIES_LIGHT_JUMP_EV."""
    series = []
    for shot in sorted(shots, key=lambda s: s.time):
        last = series[-1][-1] if series else None
        if last and shot.time - last.time <= SERIES_GAP_S and abs(shot.scene_level - last.scene_level) <= SERIES_LIGHT_JUMP_EV:
            series[-1].append(shot)
        else:
            series.append([shot])
    return series


def series_targets(series, strength):
    """Per RAW path in a series of two or more, the brightness to grade it at: its own graded brightness moved
    `strength` of the way to the series median, so a set reads evenly the way a Lightroom user matches exposure
    across a set before colour work."""
    targets = {}
    for group in series:
        if len(group) < 2:
            continue
        median = float(np.median([s.brightness for s in group]))
        for shot in group:
            targets[shot.path] = shot.brightness + strength * (median - shot.brightness)
    return targets
