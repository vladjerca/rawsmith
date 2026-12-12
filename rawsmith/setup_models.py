import shutil
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/vladjerca/rawsmith/releases/download/v0.1.0"
RELEASE_FILES = {
    "rawsmith-style.pt": ROOT / "checkpoints/regions/last.pt",
    "yunet.onnx": ROOT / "weights/yunet.onnx",
    "face_landmarker.task": ROOT / "weights/face_landmarker.task",
    "easyportrait_fp_512.onnx": ROOT / "weights/easyportrait_fp_512.onnx",
}
SEGFORMER = "nvidia/segformer-b2-finetuned-ade-512-512"
SEGFORMER_DIR = ROOT / "weights/segformer_b2_ade"
CLIP = "openai/clip-vit-large-patch14"
CLIP_DIR = ROOT / "weights/clip_vit_l14"
AESTHETIC_HEAD = "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/6934dd81792f086e613a121dbce43082cb8be85e/sac%2Blogos%2Bava1-l14-linearMSE.pth"
AESTHETIC_HEAD_PATH = ROOT / "weights/aesthetic_head.pth"


def fetch_file(url, dest, echo):
    if dest.exists():
        echo(f"have {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    echo(f"downloading {dest.name}")
    request = urllib.request.Request(url, headers={"User-Agent": "rawsmith-setup"})
    with urllib.request.urlopen(request) as response, open(dest.with_suffix(".part"), "wb") as out:
        shutil.copyfileobj(response, out)
    dest.with_suffix(".part").rename(dest)


def fetch_release(echo):
    for name, dest in RELEASE_FILES.items():
        fetch_file(f"{RELEASE}/{name}", dest, echo)


def fetch_crop_scorer(echo):
    """The model that judges crops of photos with no lead person. Framing works without it, but then only straightens
    those photos."""
    fetch_file(AESTHETIC_HEAD, AESTHETIC_HEAD_PATH, echo)
    if (CLIP_DIR / "model.safetensors").exists():
        echo(f"have {CLIP_DIR.relative_to(ROOT)}")
        return
    echo(f"downloading {CLIP} from Hugging Face (1.7 GB)")
    snapshot_download(CLIP, local_dir=CLIP_DIR, allow_patterns=["config.json", "model.safetensors"])


def fetch_segformer(echo):
    """SegFormer's weights carry NVIDIA's non-commercial licence, so they are fetched on the user's machine instead of
    shipping with this GPL project."""
    if (SEGFORMER_DIR / "config.json").exists():
        echo(f"have {SEGFORMER_DIR.relative_to(ROOT)}")
        return
    echo(f"downloading {SEGFORMER} from Hugging Face (NVIDIA Source Code License, non-commercial use)")
    snapshot_download(SEGFORMER, local_dir=SEGFORMER_DIR, allow_patterns=["config.json", "*.safetensors"])
    if not any(SEGFORMER_DIR.glob("*.safetensors")):
        snapshot_download(SEGFORMER, local_dir=SEGFORMER_DIR, allow_patterns=["pytorch_model.bin"])


def fetch_all(echo=print):
    fetch_release(echo)
    fetch_segformer(echo)
    fetch_crop_scorer(echo)
