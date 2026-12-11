import hashlib
import io
import json
import math
import queue
import threading
import time
from collections import deque
from multiprocessing import shared_memory
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from rawsmith.data_prep.raw_decoder import RAW_EXTENSIONS, decode_headroom16, decode_linear16
from rawsmith.models.adaptive_lut import shoulder, apply_lut, log_encode
from rawsmith.models.registry import load_checkpoint
from rawsmith.models.svdlut import SpatialLUT, apply_bilateral_grid, crop_grid
from rawsmith.models.face_parsing import FaceParser
from rawsmith.models.local_grade import LocalGrade
from rawsmith.models.recovery import base_coefficients
from rawsmith.models.regions import regions_to_weights
from rawsmith.pipeline.bw import bw_score, pick_bw, to_black_and_white
from rawsmith.pipeline.creative import CreativeLook
from rawsmith.pipeline.series import SERIES_MAX_SHIFT_EV, group_series, read_shots, series_targets
from rawsmith.pipeline.tone import LUMA, add_vignette, pull_highlights, restore_texture, vignette_need
from rawsmith.models.lut_mlx import apply_lut_mlx
from rawsmith.pipeline.finish import finish
from rawsmith.models.residual_unet import ResidualUNet, apply_residual
from rawsmith.models.retouch_ops import retouch_face
from rawsmith.pipeline.exporter import MetadataCopier, write_jpeg

ROOT = Path(__file__).resolve().parents[2]
CACHE_NAME = ".photo-auto-cache.json"


def load_profile(name):
    data = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    parent = data.pop("extends", None)
    return {**(load_profile(parent) if parent else {}), **data}


def find_raws(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in RAW_EXTENSIONS and not p.name.startswith("."))


def file_digest(path):
    return bytes_digest(Path(path).read_bytes())


def bytes_digest(data):
    return hashlib.blake2b(data, digest_size=16).hexdigest()


@dataclass
class Settings:
    profile: dict
    retouch: float
    jpeg_quality: int
    workers: int
    skip_existing: bool
    dry_run: bool


class Grader:
    def __init__(self, checkpoint, device, backend="torch", mood=None, look_strength=1.0, highlights=0.0, creative=None, creative_strength=0.8, recover=0.0, texture=0.0, vignette=0.0):
        self.model, ckpt = load_checkpoint(checkpoint, device)
        self.highlights = highlights
        self.texture = texture
        self.vignette = vignette
        self.creative = CreativeLook(creative, creative_strength, device) if creative else None
        if isinstance(self.model, LocalGrade) and self.model.regions:
            self.model.segment(torch.zeros(1, 3, 64, 64))
        self.model.look_strength = look_strength
        self.mood = self._mood_index(ckpt.get("moods", []), mood, device)
        self.spatial = isinstance(self.model, SpatialLUT)
        self.local = isinstance(self.model, LocalGrade)
        if self.local:
            self.model.render_fixes = True
            self.model.recover = recover
        self.use_mlx = backend == "mlx" and not self.spatial and not self.local
        self.device = device

    def final_brightness(self, preview16, gain=None):
        """Median luma of a small frame after the whole grade, at this exposure gain (None: the guard's own gain)."""
        return self.final_stats(preview16, gain)[0]

    def final_stats(self, preview16, gain=None):
        """(median luma, share of pixels with a channel above BURN_LEVEL) after the whole grade."""
        graded = self(preview16, exposure=gain, analysis_step=1)
        return float(np.median(graded @ LUMA)), float((graded > BURN_LEVEL).any(-1).mean())

    def gain_for_brightness(self, preview16, base_gain, target, max_shift_ev, steps=7):
        """Exposure gain that grades a frame at the target brightness, within max_shift_ev of base_gain. Raising stops
        once the burned share would grow by more than BURN_GROWTH (plus BURN_SLACK), so matching a series never
        blows out a deliberately dark frame's highlights."""
        burn_limit = self.final_stats(preview16, base_gain)[1] * BURN_GROWTH + BURN_SLACK
        lo, hi = math.log2(base_gain) - max_shift_ev, math.log2(base_gain) + max_shift_ev
        for _ in range(steps):
            mid = (lo + hi) / 2
            brightness, burned = self.final_stats(preview16, 2**mid)
            lo, hi = (mid, hi) if brightness < target and burned <= burn_limit else (lo, mid)
        return 2 ** lo if lo > math.log2(base_gain) else 2 ** ((lo + hi) / 2)

    def preview_vignette_need(self, preview16, gain):
        return vignette_need(self(preview16, exposure=gain, analysis_step=1, vignette_need_override=0.0))

    @torch.no_grad()
    def __call__(self, linear16, scale=1.0, exposure=None, analysis_step=8, vignette_need_override=None, exposure_scale=1.0):
        unit = lambda frame: frame.float() * (scale / 65535)
        full = torch.from_numpy(linear16).permute(2, 0, 1)[None]
        step, half = analysis_step, max(1, analysis_step // 2)
        thumb = torch.nn.functional.interpolate(unit(full[..., ::step, ::step]).clamp(max=1), size=(256, 256), mode="area").to(self.device)
        gain = torch.ones(1, 1, 1, 1, device=self.device)
        maps = None
        if self.local:
            if self.model.regions:
                maps = self.model.segment(unit(full[..., ::half, ::half]).clamp(max=1)).to(self.device)
            lut, grid = self.model.fused(thumb, self.mood, maps)
            if exposure is None:
                gain = self.model.highlight_gain(lut, grid, thumb, self.model.region_weights(maps, thumb.shape[-2:]) if maps is not None else None)
                self.last_gain = float(gain)
                gain = gain * exposure_scale
            else:
                gain = exposure
        elif self.spatial:
            lut, grid, _ = self.model.fused(thumb)
        else:
            lut, _, gain = self.model.grade_params(thumb)
        if self.use_mlx:
            return apply_lut_mlx(lut[0].cpu().numpy(), np.minimum(linear16.astype(np.float32) * (scale / 65535), 1) * float(gain))
        height, rows, top = full.shape[2], [], 0
        full_maps = torch.nn.functional.interpolate(maps.cpu(), size=full.shape[2:], mode="bilinear", align_corners=False) if maps is not None else None
        coeffs = self.model.recovery_coeffs(unit(full[..., ::half, ::half]).to(self.device)) if self.local else None
        if coeffs is not None:
            coeffs = [torch.nn.functional.interpolate(c.cpu(), size=full.shape[2:], mode="bilinear", align_corners=False) for c in coeffs]
        for band in torch.split(full, 1024, dim=2):
            if self.local:
                box = torch.tensor([[top / height, 0.0, (top + band.shape[2]) / height, 1.0]])
                rows_slice = slice(top, top + band.shape[2])
                weights = regions_to_weights(full_maps[:, :, rows_slice]).to(self.device) if full_maps is not None else None
                band_coeffs = [c[:, :, rows_slice].to(self.device) for c in coeffs] if coeffs is not None else None
                rows.append(self.model.grade(lut, crop_grid(grid, box), unit(band).to(self.device), gain, weights, band_coeffs).cpu())
                top += band.shape[2]
                continue
            graded = shoulder(apply_lut(lut, log_encode(unit(band).clamp(max=1).to(self.device) * gain)))
            if self.spatial:
                box = torch.tensor([[top / height, 0.0, (top + band.shape[2]) / height, 1.0]])
                graded = apply_bilateral_grid(crop_grid(grid, box), graded)
            rows.append(graded.cpu())
            top += band.shape[2]
        person = full_maps[0, 1].numpy() if full_maps is not None else None
        graded = restore_texture(pull_highlights(torch.cat(rows, dim=2)[0].permute(1, 2, 0).numpy(), self.highlights, protect=person), self.texture)
        graded = add_vignette(graded, self.vignette, person, vignette_need_override)
        if self.creative is not None:
            graded = self.creative(graded, full_maps[:, 1:2] if full_maps is not None else None)
        return graded

    @staticmethod
    def _mood_index(names, mood, device):
        if mood in (None, "auto"):
            return None
        if mood not in names:
            raise ValueError(f"unknown mood {mood!r}; this model has: {', '.join(names) or 'no moods'}")
        return torch.tensor([names.index(mood)], device=device)


RETOUCH_MAX_SIDE = 1024


def retouch_capped(crop, masks, strength, skin_residual):
    h, w = crop.shape[:2]
    scale = min(1.0, RETOUCH_MAX_SIDE / max(h, w))
    if scale == 1.0:
        return retouch_face(crop, masks, w / 2.6, strength, skin_residual)
    size = (round(w * scale), round(h * scale))
    shrink = lambda m: cv2.resize(m, size, interpolation=cv2.INTER_AREA)
    small_masks = replace(masks, skin=shrink(masks.skin), iris=shrink(masks.iris), sclera=shrink(masks.sclera), teeth=shrink(masks.teeth))
    small = shrink(crop)
    delta = retouch_face(small, small_masks, size[0] / 2.6, strength, skin_residual) - small
    return np.clip(crop + cv2.resize(delta, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)


def apply_portrait(graded, parser, strength, skin_residual=None):
    preview_scale = 1600 / max(graded.shape[:2])
    preview = cv2.resize(graded, None, fx=preview_scale, fy=preview_scale, interpolation=cv2.INTER_AREA)
    faces = parser.detect((preview * 255).astype(np.uint8))
    if not faces:
        return graded, 0
    boxes = [tuple(round(v / preview_scale) for v in face) for face in faces]
    count = 0
    for masks in parser.parse(graded, boxes):
        x0, y0, x1, y1 = masks.box
        graded[y0:y1, x0:x1] = retouch_capped(graded[y0:y1, x0:x1], masks, strength, skin_residual)
        count += 1
    return graded, count


@dataclass
class SharedFrame:
    name: str
    shape: tuple
    digest: str
    scale: float

    def attach(self):
        self._shm = shared_memory.SharedMemory(name=self.name)
        return np.ndarray(self.shape, np.uint16, buffer=self._shm.buf)

    def release(self):
        self._shm.close()
        self._shm.unlink()


SERIES_PREVIEW_SIDE = 512
BURN_LEVEL = 0.93
BURN_GROWTH = 1.25
BURN_SLACK = 0.001
BW_FOLDER = "Black & White"


def series_preview(path):
    frame = decode_linear16(path, half_size=True)
    h, w = frame.shape[:2]
    s = SERIES_PREVIEW_SIDE / max(h, w)
    return cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def decode_to_shared(path):
    data = Path(path).read_bytes()
    frame, scale = decode_headroom16(io.BytesIO(data))
    shm = shared_memory.SharedMemory(create=True, size=frame.nbytes)
    np.ndarray(frame.shape, frame.dtype, buffer=shm.buf)[:] = frame
    shm.close()
    return SharedFrame(shm.name, frame.shape, bytes_digest(data), scale)


ENCODE_BACKLOG = 4


def decode_ahead(pool, jobs, window):
    pending = deque()
    for job in jobs:
        pending.append((job, pool.submit(decode_to_shared, job[0])))
        if len(pending) >= window:
            done, future = pending.popleft()
            yield done, future.result()
    while pending:
        done, future = pending.popleft()
        yield done, future.result()


class Engine:
    def __init__(self, settings: Settings):
        cv2.setNumThreads(1)
        self.settings = settings
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.grader = Grader(ROOT / settings.profile["checkpoint"], self.device, settings.profile.get("lut_backend", "torch"), settings.profile.get("mood"), settings.profile.get("look_strength", 1.0), settings.profile.get("highlights", 0.0), settings.profile.get("creative_look"), settings.profile.get("creative_strength", 0.8), settings.profile.get("recover_highlights", 0.0), settings.profile.get("texture", 0.0), settings.profile.get("vignette", 0.0))
        self.portrait = settings.profile["portrait"] and settings.retouch > 0
        self._local = threading.local()
        self.skin_residual = self._load_skin_model(settings.profile.get("skin_model"))

    @property
    def parser(self):
        if not hasattr(self._local, "parser"):
            self._local.parser = FaceParser(self.settings.profile["min_face_px"])
        return self._local.parser

    def _load_skin_model(self, path):
        if not path or not self.portrait:
            return None
        unet = ResidualUNet().to(self.device).eval()
        unet.load_state_dict(torch.load(ROOT / path, map_location="cpu")["state"])
        return lambda crop, mask, strength: apply_residual(unet, crop, mask, strength, self.device)

    def _plan_shoot(self, raws, stats):
        """Per RAW path: (exposure scale on top of the highlight guard, shared vignette need or None, also render black and white). Groups
        the shoot into series first so exposure, vignette and black-and-white picks are decided per series."""
        profile = self.settings.profile
        strength = profile.get("series_exposure", 0.0)
        black_and_white = profile.get("black_and_white", False)
        if not self.grader.local or len(raws) < 2 or not (strength > 0 or self.grader.vignette > 0 or black_and_white):
            return {}
        shots = read_shots(raws)
        with ProcessPoolExecutor(self.settings.workers) as pool:
            previews = dict(zip([s.path for s in shots], pool.map(series_preview, [s.path for s in shots])))
        for shot in shots:
            shot.brightness = self.grader.final_brightness(previews[shot.path])
            shot.gain = self.grader.last_gain
            shot.scene_level = shot.camera_ev + math.log2(max(float(np.median(previews[shot.path].astype(np.float32) @ LUMA)) / 65535, 1e-6))
        series = group_series(shots)
        stats["series"] = sum(len(g) > 1 for g in series)
        exposures = {}
        if strength > 0:
            exposures = {path: self.grader.gain_for_brightness(previews[path], next(s.gain for s in shots if s.path == path), target, SERIES_MAX_SHIFT_EV) for path, target in series_targets(series, strength).items()}
        needs = {}
        if self.grader.vignette > 0:
            for group in series:
                shared = float(np.median([self.grader.preview_vignette_need(previews[s.path], exposures.get(s.path, s.gain)) for s in group]))
                needs.update({s.path: shared for s in group})
        picks = set()
        if black_and_white:
            scores = {s.path: bw_score(self.grader(previews[s.path], exposure=exposures.get(s.path, s.gain), analysis_step=1, vignette_need_override=needs.get(s.path))) for s in shots}
            picks = pick_bw(scores, series)
            stats["black_and_white"] = len(picks)
        return {s.path: (exposures[s.path] / s.gain if s.path in exposures else 1.0, needs.get(s.path), s.path in picks) for s in shots}

    def run(self, input_dir, output_dir, on_progress=None):
        output_dir = Path(output_dir)
        raws = find_raws(input_dir)
        cache_path = output_dir / CACHE_NAME
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        jobs = []
        for raw in raws:
            dest = output_dir / raw.relative_to(input_dir).with_suffix(".jpg")
            if self.settings.skip_existing and dest.exists() and cache.get(str(dest)) == file_digest(raw):
                continue
            jobs.append((raw, dest))
        if self.settings.dry_run:
            return {"found": len(raws), "to_process": len(jobs), "skipped": len(raws) - len(jobs), "jobs": [str(r) for r, _ in jobs]}
        output_dir.mkdir(parents=True, exist_ok=True)
        stats = {"processed": 0, "faces": 0, "seconds": 0.0, "skipped": len(raws) - len(jobs)}
        start = time.time()
        plan = self._plan_shoot([raw for raw, _ in jobs], stats)
        stats_lock = threading.Lock()
        copiers = []

        def copier():
            if not hasattr(self._local, "meta"):
                self._local.meta = MetadataCopier()
                with stats_lock:
                    copiers.append(self._local.meta)
            return self._local.meta
        encode_queue = queue.Queue(maxsize=ENCODE_BACKLOG)

        def encoder():
            while (item := encode_queue.get()) is not None:
                raw, dest, handle = item
                exposure_scale, need, black_and_white = plan.get(str(raw), (1.0, None, False))
                image = self.grader(handle.attach(), handle.scale, vignette_need_override=need, exposure_scale=exposure_scale)
                handle.release()
                image = finish(image, self.settings.profile.get("finish", 0.0), exposure_strength=self.settings.profile.get("finish_exposure", 0.0))
                if self.portrait:
                    image, faces = apply_portrait(image, self.parser, self.settings.retouch, self.skin_residual)
                    with stats_lock:
                        stats["faces"] += faces
                dest.parent.mkdir(parents=True, exist_ok=True)
                write_jpeg(dest, image, self.settings.jpeg_quality)
                copier().copy(raw, dest)
                if black_and_white:
                    bw_dest = dest.parent / BW_FOLDER / dest.name
                    bw_dest.parent.mkdir(parents=True, exist_ok=True)
                    write_jpeg(bw_dest, to_black_and_white(image), self.settings.jpeg_quality)
                    copier().copy(raw, bw_dest)
                cache[str(dest)] = handle.digest
                encode_queue.task_done()
            encode_queue.task_done()

        threads = [threading.Thread(target=encoder, daemon=True) for _ in range(max(2, self.settings.workers))]
        for t in threads:
            t.start()
        try:
            with ProcessPoolExecutor(self.settings.workers) as decoders:
                for (raw, dest), handle in decode_ahead(decoders, jobs, self.settings.workers + 2):
                    encode_queue.put((raw, dest, handle))
                    stats["processed"] += 1
                    if on_progress:
                        on_progress(stats["processed"], len(jobs))
            for _ in threads:
                encode_queue.put(None)
            encode_queue.join()
        finally:
            for meta in copiers:
                meta.close()
            cache_path.write_text(json.dumps(cache, indent=1))
        stats["seconds"] = round(time.time() - start, 1)
        stats["frames_per_second"] = round(stats["processed"] / max(stats["seconds"], 1e-6), 2)
        return stats
