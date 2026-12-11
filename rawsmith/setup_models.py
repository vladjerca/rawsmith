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


def fetch_release(echo):
    for name, dest in RELEASE_FILES.items():
        if dest.exists():
            echo(f"have {dest.relative_to(ROOT)}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        echo(f"downloading {name}")
        request = urllib.request.Request(f"{RELEASE}/{name}", headers={"User-Agent": "rawsmith-setup"})
        with urllib.request.urlopen(request) as response, open(dest.with_suffix(".part"), "wb") as out:
            shutil.copyfileobj(response, out)
        dest.with_suffix(".part").rename(dest)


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
