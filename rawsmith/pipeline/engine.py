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
from rawsmith.models.recovery import DETAIL_EPS, DETAIL_SHARPNESS, HighlightDetail, base_coefficients, detail_need
from rawsmith.models.regions import regions_to_weights
from rawsmith.pipeline.bw import bw_score, pick_bw, to_black_and_white
from rawsmith.pipeline.creative import CreativeLook
from rawsmith.pipeline.framing import CropScorer, apply_frame, face_detector, find_frame
from rawsmith.pipeline.memory import wait_for_memory, workers_for_budget
from rawsmith.pipeline.series import SERIES_MAX_SHIFT_EV, group_series, read_shots, series_targets
from rawsmith.pipeline.skin import ease_red_skin
from rawsmith.pipeline.tone import LUMA, add_vignette, pull_highlights, restore_texture, snap_outline, vignette_need
from rawsmith.models.lut_mlx import apply_lut_mlx
from rawsmith.pipeline.finish import finish
from rawsmith.models.residual_unet import ResidualUNet, apply_residual
from rawsmith.models.retouch_ops import retouch_face
from rawsmith.pipeline.eyes import brighten_eye_whites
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


GRADE_ROWS = 256


def upsample_rows(image, size, top, bottom):
    """Rows top to bottom of a (n, c, h, w) map scaled bilinearly to `size`, without building the full-size map."""
    h, height = image.shape[2], size[0]
    y = ((np.arange(top, bottom) + 0.5) * h / height - 0.5).clip(0, h - 1)
    above = np.floor(y).astype(np.int64)
    index = lambda rows: torch.from_numpy(rows).to(image.device)
    mix = torch.from_numpy((y - above).astype(np.float32)).to(image.device)[None, None, :, None]
    rows = image[:, :, index(above)] * (1 - mix) + image[:, :, index(np.minimum(above + 1, h - 1))] * mix
    return torch.nn.functional.interpolate(rows, size=(bottom - top, size[1]), mode="bilinear", align_corners=False)


class Grader:
    def __init__(self, checkpoint, device, backend="torch", mood=None, look_strength=1.0, highlights=0.0, creative=None, creative_strength=0.8, recover=0.0, texture=0.0, vignette=0.0, highlight_detail=0.0):
        self.model, ckpt = load_checkpoint(checkpoint, device)
        self._gpu_lock = threading.RLock()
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
            self.model.highlight_detail = highlight_detail
        self.use_mlx = backend == "mlx" and not self.spatial and not self.local
        self.device = device

    def final_stats(self, preview16, gain=None, analysis=None):
        """(median luma, share of pixels with a channel above BURN_LEVEL) after the whole grade."""
        graded = self(preview16, exposure=gain, analysis_step=1, analysis=analysis)
        return float(np.median(graded @ LUMA)), float((graded > BURN_LEVEL).any(-1).mean())

    def gain_for_brightness(self, preview16, base_gain, base_burn, target, max_shift_ev, analysis=None, steps=7):
        """Exposure gain that grades a frame at the target brightness, within max_shift_ev of base_gain. Raising stops
        once the burned share would grow by more than BURN_GROWTH (plus BURN_SLACK), so matching a series never
        blows out a deliberately dark frame's highlights."""
        burn_limit = base_burn * BURN_GROWTH + BURN_SLACK
        lo, hi = math.log2(base_gain) - max_shift_ev, math.log2(base_gain) + max_shift_ev
        for _ in range(steps):
            mid = (lo + hi) / 2
            brightness, burned = self.final_stats(preview16, 2**mid, analysis)
            lo, hi = (mid, hi) if brightness < target and burned <= burn_limit else (lo, mid)
        return 2 ** lo if lo > math.log2(base_gain) else 2 ** ((lo + hi) / 2)

    @torch.no_grad()
    def analyse(self, linear16, scale=1.0, analysis_step=8):
        with self._gpu_lock:
            return self._analyse(linear16, scale, analysis_step)

    def _analyse(self, linear16, scale, analysis_step):
        """Everything about a frame that does not depend on its exposure: region maps, colour tables, the highlight
        guard's gain and the highlight recovery base. The series pass grades each preview many times and reuses this."""
        unit = lambda frame: frame.float() * (scale / 65535)
        full = torch.from_numpy(linear16).permute(2, 0, 1)[None]
        step, half = analysis_step, max(1, analysis_step // 2)
        thumb = torch.nn.functional.interpolate(unit(full[..., ::step, ::step]).clamp(max=1), size=(256, 256), mode="area").to(self.device)
        guard = torch.ones(1, 1, 1, 1, device=self.device)
        lut = grid = maps = None
        if self.local:
            if self.model.regions:
                maps = self.model.segment(unit(full[..., ::half, ::half]).clamp(max=1)).to(self.device)
            lut, grid = self.model.fused(thumb, self.mood, maps)
            guard = self.model.highlight_gain(lut, grid, thumb, self.model.region_weights(maps, thumb.shape[-2:]) if maps is not None else None)
        elif self.spatial:
            lut, grid, _ = self.model.fused(thumb)
        else:
            lut, _, guard = self.model.grade_params(thumb)
        coeffs = detail = None
        if self.local:
            reduced = unit(full[..., ::half, ::half]).to(self.device)
            coeffs = self.model.recovery_coeffs(reduced)
            if coeffs is not None and maps is not None and self.model.highlight_detail > 0:
                zones = regions_to_weights(maps)[:, :2]
                need = detail_need(reduced, guard, zones)
                if need > 0:
                    detail = HighlightDetail(base_coefficients(reduced, DETAIL_EPS, DETAIL_SHARPNESS, maps[:, 1:2]), zones, need)
        return {"lut": lut, "grid": grid, "guard": guard, "maps": maps, "coeffs": coeffs, "detail": detail}

    def pull_guard(self, analysis, person):
        """Where the finished picture's highlight pull stays off: people, and areas already brought down before the
        colour tables."""
        detail = analysis["detail"]
        if detail is None:
            return person
        done = self.model.highlight_detail * detail.need * detail.zones[0].sum(0)
        h, w = person.shape
        return np.minimum(person + cv2.resize(done.cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR), 1)

    @torch.no_grad()
    def find_people(self, rgb8):
        """Soft (h, w) person map of a finished picture; empty for models without regions."""
        h, w = rgb8.shape[:2]
        if not (self.local and self.model.regions):
            return np.zeros((h, w), np.float32)
        linear = torch.from_numpy((rgb8.astype(np.float32) / 255) ** 2.2).permute(2, 0, 1)[None]
        with self._gpu_lock:
            maps = self.model.segment(linear)
        return cv2.resize(maps[0, 1].float().cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def person_map(maps, image):
        """Full-size (h, w) person map that follows the edges of the image, or None for models without regions."""
        return None if maps is None else snap_outline(maps[0, 1].float().cpu().numpy(), image)

    @torch.no_grad()
    def __call__(self, linear16, scale=1.0, exposure=None, analysis_step=8, vignette_need_override=None, exposure_scale=1.0, analysis=None):
        unit = lambda frame: frame.float() * (scale / 65535)
        full = torch.from_numpy(linear16).permute(2, 0, 1)[None]
        a = analysis if analysis is not None else self.analyse(linear16, scale, analysis_step)
        lut, grid, maps, coeffs = a["lut"], a["grid"], a["maps"], a["coeffs"]
        gain = a["guard"]
        if self.local:
            self.last_gain = float(gain)
            gain = gain * exposure_scale if exposure is None else exposure
        if self.use_mlx:
            return apply_lut_mlx(lut[0].cpu().numpy(), np.minimum(linear16.astype(np.float32) * (scale / 65535), 1) * float(gain))
        size = full.shape[2:]
        with self._gpu_lock:
            image = self._grade_rows(full, unit, size, lut, grid, maps, coeffs, gain, a["detail"])
        person = a.get("person")
        if person is None:
            person = a["person"] = self.person_map(maps, image)
        image = pull_highlights(image, self.highlights, protect=self.pull_guard(a, person), out=image)
        image = restore_texture(image, self.texture, out=image)
        image = add_vignette(image, self.vignette, person, vignette_need_override, out=image)
        if self.creative is not None:
            with self._gpu_lock:
                image = self.creative(image, torch.from_numpy(person)[None, None] if person is not None else None)
        return image

    def _grade_rows(self, full, unit, size, lut, grid, maps, coeffs, gain, detail=None):
        """Grades a frame in bands of rows on the GPU. Callers hold the GPU lock: threads sharing Metal while one frees
        its memory pool can abort the process, and queueing every frame's bands at once multiplies that pool."""
        height, width = size
        image = np.empty((height, width, 3), np.float32)
        for top in range(0, height, GRADE_ROWS):
            bottom = min(top + GRADE_ROWS, height)
            band = unit(full[:, :, top:bottom]).to(self.device)
            box = torch.tensor([[top / height, 0.0, bottom / height, 1.0]])
            if self.local:
                weights = regions_to_weights(upsample_rows(maps, size, top, bottom)) if maps is not None else None
                band_coeffs = [upsample_rows(c, size, top, bottom) for c in coeffs] if coeffs is not None else None
                band_detail = HighlightDetail([upsample_rows(c, size, top, bottom) for c in detail.coeffs], upsample_rows(detail.zones, size, top, bottom), detail.need) if detail is not None else None
                graded = self.model.grade(lut, crop_grid(grid, box), band, gain, weights, band_coeffs, band_detail)
            else:
                graded = shoulder(apply_lut(lut, log_encode(band.clamp(max=1) * gain)))
                if self.spatial:
                    graded = apply_bilateral_grid(crop_grid(grid, box), graded)
            image[top:bottom] = graded[0].permute(1, 2, 0).cpu().numpy()
        if self.device.type == "mps" and height > 4 * GRADE_ROWS:
            torch.mps.empty_cache()
        return image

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


def apply_portrait(graded, parser, strength, skin_residual=None, person=None, eye_whites=0.0):
    preview_scale = 1600 / max(graded.shape[:2])
    preview = cv2.resize(graded, None, fx=preview_scale, fy=preview_scale, interpolation=cv2.INTER_AREA)
    faces = parser.detect((preview * 255).astype(np.uint8))
    if not faces:
        return graded, 0
    boxes = [tuple(round(v / preview_scale) for v in face) for face in faces]
    graded = ease_red_skin(graded, boxes, person)
    count = 0
    for masks in parser.parse(graded, boxes):
        x0, y0, x1, y1 = masks.box
        graded[y0:y1, x0:x1] = retouch_capped(graded[y0:y1, x0:x1], masks, strength, skin_residual)
        brighten_eye_whites(graded[y0:y1, x0:x1], masks.sclera, masks.iris, eye_whites)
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
FRAMED_FOLDER = "Framed"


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
        if pending:
            wait_for_memory()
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
        self.grader = Grader(ROOT / settings.profile["checkpoint"], self.device, settings.profile.get("lut_backend", "torch"), settings.profile.get("mood"), settings.profile.get("look_strength", 1.0), settings.profile.get("highlights", 0.0), settings.profile.get("creative_look"), settings.profile.get("creative_strength", 0.8), settings.profile.get("recover_highlights", 0.0), settings.profile.get("texture", 0.0), settings.profile.get("vignette", 0.0), settings.profile.get("highlight_detail", 0.0))
        self.portrait = settings.profile["portrait"] and settings.retouch > 0
        self._local = threading.local()
        self.skin_residual = self._load_skin_model(settings.profile.get("skin_model"))
        self.framing = settings.profile.get("framing", False)
        self.crop_scorer = CropScorer(self.device) if self.framing and CropScorer.available() else None

    @property
    def framing_detector(self):
        if not hasattr(self._local, "framing_detector"):
            self._local.framing_detector = face_detector()
        return self._local.framing_detector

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
        """Per RAW path: (exposure scale on top of the highlight guard, shared vignette need or None, also render
        black and white). Groups the shoot into series first so exposure, vignette and black-and-white picks are
        decided per series."""
        profile = self.settings.profile
        strength = profile.get("series_exposure", 0.0)
        black_and_white = profile.get("black_and_white", False)
        if not self.grader.local or len(raws) < 2 or not (strength > 0 or self.grader.vignette > 0 or black_and_white):
            return {}
        shots = read_shots(raws)
        with ProcessPoolExecutor(self.settings.workers) as pool:
            previews = dict(zip([s.path for s in shots], pool.map(series_preview, [s.path for s in shots])))
        analyses, burns = {}, {}
        for shot in shots:
            analyses[shot.path] = self.grader.analyse(previews[shot.path], analysis_step=1)
            shot.gain = float(analyses[shot.path]["guard"])
            shot.brightness, burns[shot.path] = self.grader.final_stats(previews[shot.path], None, analyses[shot.path])
            shot.scene_level = shot.camera_ev + math.log2(max(float(np.median(previews[shot.path].astype(np.float32) @ LUMA)) / 65535, 1e-6))
        series = group_series(shots)
        stats["series"] = sum(len(g) > 1 for g in series)
        exposures = {}
        if strength > 0:
            gains = {s.path: s.gain for s in shots}
            exposures = {path: self.grader.gain_for_brightness(previews[path], gains[path], burns[path], target, SERIES_MAX_SHIFT_EV, analyses[path]) for path, target in series_targets(series, strength).items()}
        unvignetted = {s.path: self.grader(previews[s.path], exposure=exposures.get(s.path, s.gain), analysis_step=1, vignette_need_override=0.0, analysis=analyses[s.path]) for s in shots} if self.grader.vignette > 0 or black_and_white else {}
        needs = {}
        if self.grader.vignette > 0:
            for group in series:
                shared = float(np.median([vignette_need(unvignetted[s.path]) for s in group]))
                needs.update({s.path: shared for s in group})
        picks = set()
        if black_and_white:
            scores = {s.path: bw_score(self._finish_preview(unvignetted[s.path], analyses[s.path], needs.get(s.path))) for s in shots}
            picks = pick_bw(scores, series)
            stats["black_and_white"] = len(picks)
        return {s.path: (exposures[s.path] / s.gain if s.path in exposures else 1.0, needs.get(s.path), s.path in picks) for s in shots}

    def _finish_preview(self, unvignetted, analysis, need):
        """The steps the grade applies after the vignette-free preview: the shared vignette, then any creative look."""
        person = analysis["person"]
        graded = add_vignette(unvignetted, self.grader.vignette, person, need)
        if self.grader.creative is not None:
            graded = self.grader.creative(graded, torch.from_numpy(person)[None, None] if person is not None else None)
        return graded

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
        workers = workers_for_budget(self.settings.workers, self.settings.profile.get("memory_share", 0.5))
        self.settings = replace(self.settings, workers=workers)
        stats = {"processed": 0, "faces": 0, "seconds": 0.0, "skipped": len(raws) - len(jobs), "workers": workers, "framed": 0}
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
        encode_queue = queue.Queue(maxsize=min(ENCODE_BACKLOG, self.settings.workers))

        def encoder():
            while (item := encode_queue.get()) is not None:
                raw, dest, handle = item
                exposure_scale, need, black_and_white = plan.get(str(raw), (1.0, None, False))
                frame = handle.attach()
                analysis = self.grader.analyse(frame, handle.scale)
                image = self.grader(frame, handle.scale, analysis=analysis, vignette_need_override=need, exposure_scale=exposure_scale)
                del frame
                handle.release()
                image = finish(image, self.settings.profile.get("finish", 0.0), exposure_strength=self.settings.profile.get("finish_exposure", 0.0))
                if self.portrait:
                    image, faces = apply_portrait(image, self.parser, self.settings.retouch, self.skin_residual, analysis.get("person"), self.settings.profile.get("eye_whites", 0.0))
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
                if self.framing:
                    frame = find_frame(image, self.grader.find_people, self.framing_detector, self.crop_scorer, self.grader._gpu_lock)
                    framed_dest = dest.parent / FRAMED_FOLDER / dest.name
                    if frame.changes:
                        framed_dest.parent.mkdir(parents=True, exist_ok=True)
                        write_jpeg(framed_dest, apply_frame(image, frame), self.settings.jpeg_quality)
                        copier().copy(raw, framed_dest)
                        with stats_lock:
                            stats["framed"] += 1
                    else:
                        framed_dest.unlink(missing_ok=True)
                cache[str(dest)] = handle.digest
                encode_queue.task_done()
            encode_queue.task_done()

        threads = [threading.Thread(target=encoder, daemon=True) for _ in range(self.settings.workers)]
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
