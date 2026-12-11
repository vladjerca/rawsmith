import torch

from rawsmith.models.adaptive_lut import AdaptiveLUT
from rawsmith.models.svdlut import SpatialLUT
from rawsmith.models.local_grade import LocalGrade

ARCHES = {"lut": AdaptiveLUT, "svdlut": SpatialLUT, "local": LocalGrade}


def build_model(arch, n_luts, exposure=False, auto_exposure=True, n_moods=0, regions=False):
    if n_moods or regions:
        return ARCHES[arch](n_luts=n_luts, n_moods=n_moods, regions=regions)
    if exposure:
        return ARCHES[arch](n_luts=n_luts, exposure=True, auto_exposure=auto_exposure)
    return ARCHES[arch](n_luts=n_luts)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(ckpt.get("arch", "lut"), ckpt["n_luts"], ckpt.get("exposure", False), ckpt.get("auto_exposure", True), len(ckpt.get("moods", [])), ckpt.get("regions", False))
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval(), ckpt
