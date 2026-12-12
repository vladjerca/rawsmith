import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
CLIP_DIR = WEIGHTS / "clip_vit_l14"
HEAD_PATH = WEIGHTS / "aesthetic_head.pth"
CLIP_SIDE = 224
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
PREVIEW_SIDE = 1024
MIN_TILT, MAX_TILT = 0.5, 3.0
MIN_SCALE = 0.68
MAX_KEPT_AREA = 0.87
EYE_LINE = 0.34
THIRDS = (1 / 3, 0.5, 2 / 3)
MIN_RULE_GAIN = 0.035
MIN_SCORE_GAIN = 0.227
SCENE_GRIDS = {0.84: 4, 0.76: 5}
EDGE_GAP = 0.012
SIDE_MARGIN = 0.12
LOWEST_FACE = 0.6


@dataclass
class Frame:
    """A turn in degrees, then a crop (x, y, scale) as shares of the turned picture. One scale for both sides, so a
    framed photo always keeps its shape."""

    tilt: float = 0.0
    crop: tuple = (0.0, 0.0, 1.0)

    @property
    def changes(self):
        return self.tilt != 0 or self.crop[2] < 1


def line_segments(rgb8, person):
    """(middle x, angle 0 to 180, length) of the straight edges that are not on people."""
    h, w = rgb8.shape[:2]
    found = cv2.createLineSegmentDetector().detect(cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY))[0]
    if found is None:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    ends = found.reshape(-1, 4)
    step, middle = ends[:, 2:] - ends[:, :2], (ends[:, :2] + ends[:, 2:]) / 2
    length = np.hypot(*step.T)
    keep = length > 0.04 * max(h, w)
    if person is not None:
        keep &= person[middle[:, 1].astype(int).clip(0, h - 1), middle[:, 0].astype(int).clip(0, w - 1)] < 0.4
    return middle[keep, 0] / w, (np.degrees(np.arctan2(step[keep, 1], step[keep, 0])) + 180) % 180, length[keep]


def shared_lean(lean, length, x, slopes):
    """The (roll, agreeing lines) most of the length shares. `slopes` lets walls lean more toward the sides, as they do
    when the camera points up."""
    best, roll, slope = 0.0, 0.0, 0.0
    for r in np.arange(-6, 6.01, 0.1):
        for s in slopes:
            score = (length * np.exp(-(((lean - r - s * x) / 0.5) ** 2))).sum() - abs(s) * 0.002 * length.sum()
            if score > best:
                best, roll, slope = score, r, s
    return roll, abs(lean - roll - slope * x) < 0.7


def find_tilt(rgb8, person):
    """Degrees to turn the picture so its walls stand upright, or 0 when the edges are unclear or the turn is large.
    Level lines only ever back up the walls: alone they are usually a road or a quay seen at an angle."""
    x, angle, length = line_segments(rgb8, person)
    side = max(rgb8.shape[:2])
    evidence = {}
    for name, lean, limit, position, slopes in (
        ("walls", angle - 90, 14, x - 0.5, np.arange(-30, 30.1, 2)),
        ("level", (angle + 90) % 180 - 90, 6, np.zeros_like(x), [0]),
    ):
        near = abs(lean) < limit
        if near.sum() < 4:
            continue
        roll, agree = shared_lean(lean[near], length[near], position[near], slopes)
        if not agree.any():
            continue
        px, agreeing = x[near][agree], length[near][agree]
        both_sides = min(agreeing[px < 0.45].sum(), agreeing[px > 0.55].sum()) / agreeing.sum()
        evidence[name] = (roll, agreeing.sum() / length[near].sum(), agreeing.sum() / side, agree.sum(), both_sides)
    walls, level = evidence.get("walls"), evidence.get("level")
    clear_walls = walls is not None and walls[1] > 0.4 and walls[2] > 1.2 and walls[3] >= 8 and walls[4] > 0.15
    clear_level = level is not None and level[1] > 0.45 and level[2] > 1.0 and level[3] >= 6
    if walls and level and abs(walls[0] - level[0]) < 0.8 and (clear_walls or clear_level):
        tilt = (walls[0] * walls[2] + level[0] * level[2]) / (walls[2] + level[2])
    elif clear_walls and not clear_level and walls[2] > 2.5:
        tilt = walls[0]
    else:
        return 0.0
    return float(tilt) if MIN_TILT <= abs(tilt) <= MAX_TILT else 0.0


def turned_size(h, w, tilt):
    """Share of each side left after turning and trimming the empty corners, at the same shape."""
    t = abs(math.radians(tilt))
    return 1 / (math.cos(t) + math.sin(t) * max(h / w, w / h))


def apply_frame(image, frame):
    """The framed picture. A crop alone copies pixels; a turn resamples once, straight into the crop."""
    h, w = image.shape[:2]
    x, y, scale = frame.crop
    share = turned_size(h, w, frame.tilt)
    size = (int(share * scale * w), int(share * scale * h))
    left, top = ((1 - share) / 2 + share * x) * w, ((1 - share) / 2 + share * y) * h
    if not frame.tilt:
        left, top = min(round(left), w - size[0]), min(round(top), h - size[1])
        return image[top : top + size[1], left : left + size[0]]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), frame.tilt, 1)
    matrix[:, 2] -= (left, top)
    out = cv2.warpAffine(image, matrix, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 1, out=out) if out.dtype == np.float32 else out


def turn_faces(faces, h, w, tilt):
    """Face boxes and eye points (x, y, w, h, eye x, eye y, eye x, eye y) after a turn with apply_frame."""
    if not tilt or not len(faces):
        return faces
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1)
    share = turned_size(h, w, tilt)
    matrix[:, 2] -= ((1 - share) / 2 * w, (1 - share) / 2 * h)
    turn = lambda points: points @ matrix[:, :2].T + matrix[:, 2]
    out = faces.copy()
    for before, after in zip(faces, out):
        after[4:8] = turn(before[4:8].reshape(2, 2)).ravel()
        after[:2] = turn(before[None, :2] + before[2:4] / 2)[0] - before[2:4] / 2
    return out


class People:
    """Where the people are in a picture, to tell which crops would cut into them."""

    def __init__(self, person, faces):
        self.h, self.w = person.shape
        _, self.labels, self.stats, _ = cv2.connectedComponentsWithStats((person > 0.5).astype(np.uint8))
        self.areas = self.stats[1:, cv2.CC_STAT_AREA]
        self.biggest = self.areas.max(initial=0)
        self.faces = [f for f in faces if f[3] > 0.05 * self.h]
        left, top, width = self.stats[1:, 0], self.stats[1:, 1], self.stats[1:, 2]
        cut_by_frame = (left <= 2) | (top <= 2) | (left + width >= self.w - 2)
        with_face = np.isin(np.arange(1, len(self.stats)), [self._body(f) for f in self.faces if self._leads(f)])
        self.strays = cut_by_frame & ~with_face

    def _leads(self, face):
        """Whether a found face can belong to a subject: not at the side of the picture, and high on its body. The
        detector sometimes takes a pair of hands for a face."""
        body = self._body(face)
        if not body or not SIDE_MARGIN < (face[0] + face[2] / 2) / self.w < 1 - SIDE_MARGIN:
            return False
        return face[1] + face[3] / 2 < self.stats[body, 1] + LOWEST_FACE * self.stats[body, 3]

    def _body(self, face):
        x, y = face[0] + face[2] / 2, face[1] + face[3] / 2
        return self.labels[int(np.clip(y, 0, self.h - 1)), int(np.clip(x, 0, self.w - 1))]

    def lead(self):
        """(body middle x, eye height) of the one person the photo is about, as shares, or None."""
        faces = sorted(self.faces, key=lambda f: -f[3])
        if not faces or faces[0][3] > 0.3 * self.h or (len(faces) > 1 and faces[1][3] > 0.6 * faces[0][3]):
            return None
        face = faces[0]
        if not self._leads(face):
            return None
        body = self._body(face)
        if self.areas[body - 1] < max(0.06 * self.h * self.w, 0.6 * self.biggest):
            return None
        return np.nonzero(self.labels == body)[1].mean() / self.w, (face[5] + face[7]) / 2 / self.h

    def allow(self, crop, keep_strays=True):
        """A crop may drop small figures whole, and strays: people the frame already cuts off who show no subject's
        face. It never cuts into anyone, brings a new edge up against a main person or crowds a face. Without
        `keep_strays`, a crop that leaves a stray in is refused, because cropping would only make it larger."""
        h, w = self.h, self.w
        x, y, s = crop
        x0, y0, x1, y1 = round(x * w), round(y * h), round((x + s) * w), round((y + s) * h)
        inside = np.bincount(self.labels[y0:y1, x0:x1].ravel(), minlength=len(self.stats))[1:]
        gap = EDGE_GAP * max(h, w)
        for (left, top, width, height, area), kept, stray in zip(self.stats[1:], inside, self.strays):
            if stray and area > 0.005 * h * w:
                if kept < 0.01 * area:
                    continue
                if not keep_strays:
                    return False
            if area >= 0.5 * self.biggest and area > 0.01 * h * w:
                if (x0 > 1 and left < x0 + gap) or (x1 < w - 1 and left + width > x1 - gap):
                    return False
                if (y0 > 1 and top < y0 + gap) or (y1 < h - 1 and top + height > y1 - gap):
                    return False
            if area < 0.0008 * h * w or kept > 0.98 * area:
                continue
            minor = area < 0.12 * self.biggest or (self.biggest < 0.02 * h * w and area < 0.5 * self.biggest)
            if not (minor and kept < 0.05 * area):
                return False
        for fx, fy, fw, fh in (f[:4] for f in self.faces):
            if fy - y0 < min(0.6 * fh, fy) - 1:
                return False
            if min(fx - x0, x1 - fx - fw) < min(0.7 * fw, fx, w - fx - fw) - 1:
                return False
        return True


def portrait_crop(people):
    """The crop that best puts the lead person's eyes near the upper third and their body on a third or the middle, or
    None when the photo has no lead person or already sits about as well."""
    lead = people.lead()
    if lead is None:
        return None
    body_x, eye_y = lead

    def misplaced(x, y, s):
        return abs((eye_y - y) / s - EYE_LINE) + 0.5 * min(abs((body_x - x) / s - t) for t in THIRDS) + 0.12 * (1 - s)

    limit = misplaced(0, 0, 1) - MIN_RULE_GAIN
    options = []
    for s in np.arange(MIN_SCALE, 1, 0.03):
        if s * s >= MAX_KEPT_AREA:
            break
        for y in np.linspace(0, 1 - s, 9):
            for x in np.linspace(0, 1 - s, 9):
                cost = misplaced(x, y, s)
                if cost < limit and (eye_y - y) / s > 0.24:
                    options.append((cost, float(x), float(y), float(s)))
    return next((option[1:] for option in sorted(options) if people.allow(option[1:])), None)


class CropScorer:
    """LAION's aesthetic predictor: a small head on CLIP ViT-L/14 picture embeddings, about 1 to 10."""

    def __init__(self, device):
        from transformers import CLIPVisionModelWithProjection

        self.device = device
        self.clip = CLIPVisionModelWithProjection.from_pretrained(CLIP_DIR, local_files_only=True, dtype=torch.float16).to(device).eval()
        weights = torch.load(HEAD_PATH, map_location=device, weights_only=True)
        self.layers = [(weights[f"layers.{i}.weight"], weights[f"layers.{i}.bias"]) for i in (0, 2, 4, 6, 7)]

    @staticmethod
    def available():
        return HEAD_PATH.exists() and (CLIP_DIR / "model.safetensors").exists()

    @torch.no_grad()
    def __call__(self, pictures):
        views = []
        for picture in pictures:
            h, w = picture.shape[:2]
            scale = CLIP_SIDE / min(h, w)
            small = cv2.resize(picture, (max(CLIP_SIDE, round(w * scale)), max(CLIP_SIDE, round(h * scale))), interpolation=cv2.INTER_AREA)
            top, left = (small.shape[0] - CLIP_SIDE) // 2, (small.shape[1] - CLIP_SIDE) // 2
            views.append(torch.from_numpy(small[top : top + CLIP_SIDE, left : left + CLIP_SIDE].copy()))
        batch = torch.stack(views).permute(0, 3, 1, 2).float() / 255
        out = self.clip(pixel_values=((batch - CLIP_MEAN) / CLIP_STD).to(self.device, torch.float16)).image_embeds.float()
        out = torch.nn.functional.normalize(out, dim=-1)
        for weight, bias in self.layers:
            out = torch.nn.functional.linear(out, weight, bias)
        return out[:, 0].cpu().numpy()


def scene_crop(rgb8, people, scorer):
    """The crop the scorer clearly prefers to the whole picture, or None."""
    h, w = rgb8.shape[:2]
    options = [(float(x), float(y), s) for s, n in SCENE_GRIDS.items() for y in np.linspace(0, 1 - s, n) for x in np.linspace(0, 1 - s, n)]
    options = [o for o in options if people.allow(o, keep_strays=False)]
    if not options:
        return None
    scores = scorer([rgb8] + [apply_frame(rgb8, Frame(crop=o)) for o in options])
    best = int(scores[1:].argmax())
    return options[best] if scores[best + 1] - scores[0] > MIN_SCORE_GAIN else None


def face_detector():
    return cv2.FaceDetectorYN.create(str(WEIGHTS / "yunet.onnx"), "", (320, 320), 0.7)


def find_frame(rgb, find_people, detector, scorer=None, gpu_lock=None):
    """How to straighten and crop a finished picture (float 0 to 1). Uses only general rules of composition. Without a
    scorer, photos with no lead person are straightened but not cropped. `find_people` maps an 8-bit picture to its soft
    person map: the finished picture shows blurred passers-by that the RAW data hides in shadow."""
    h, w = rgb.shape[:2]
    scale = PREVIEW_SIDE / max(h, w)
    size = (round(w * scale), round(h * scale))
    small = (cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).clip(0, 1) * 255).astype(np.uint8)
    person = find_people(small)
    detector.setInputSize(size)
    _, faces = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    faces = faces if faces is not None else np.zeros((0, 15), np.float32)
    tilt = find_tilt(small, person)
    if tilt:
        faces = turn_faces(faces, size[1], size[0], tilt)
        small, person = apply_frame(small, Frame(tilt)), apply_frame(person, Frame(tilt))
    people = People(person, faces)
    crop = portrait_crop(people)
    if crop is None and scorer is not None:
        with gpu_lock:
            crop = scene_crop(small, people, scorer)
    return Frame(tilt, crop or (0.0, 0.0, 1.0))
