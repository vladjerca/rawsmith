# rawsmith

Turns a folder of RAW photos into finished, edited JPEGs in your own style. It learns how you edit from pairs of RAW files and your finished edits, then grades new shoots the same way, locally on your Mac.

```sh
uv sync
.venv/bin/rawsmith setup                          # downloads the models (see Models)
.venv/bin/rawsmith process ./RAW ./Edits          # grade a shoot
.venv/bin/rawsmith process ./RAW ./Edits --look teal-orange --look-strength 0.8
.venv/bin/rawsmith watch                          # ~/Pictures/AutoProcess/Inbox -> Ready, RAWs -> Archive
.venv/bin/rawsmith service-plist                  # prints a launchd agent for the watcher
```

## What it does to a shoot

1. **Decodes each RAW with its highlight range intact.** White balance no longer clips red and blue early, and channels the sensor clipped are rebuilt from the channels still in range and the colour of the nearest unclipped area (`rawsmith/data_prep/raw_decoder.py`).
2. **Groups the shoot into series** by capture time and light level (`rawsmith/pipeline/series.py`).
3. **Grades each photo** with a learned, image-adaptive 3D LUT plus a bilateral grid of local colour transforms, one each for sky, people and background, found by SegFormer. A mood preset sets the look (`rawsmith/models/local_grade.py`).
4. **Pulls highlights like Lightroom's Highlights slider:** large bright areas come down and the texture on top of them stays (`rawsmith/models/recovery.py`). A second, output-side pull darkens bright skies and buildings, and leaves people alone so skin keeps its sheen. In sunlit scenes, bright stone is also brought down before the colour work and blended with a neutral render, so marble keeps its detail and does not turn pink. Frames with a pale, bright sky skip this step.
5. **Matches exposure across each series**, so a set reads evenly before colour work, the way you would sync exposure in Lightroom. A photo is never lifted into burned highlights.
6. **Adds texture and a vignette** shaped after the training edits, shared across each series and kept off people near the frame edge (`rawsmith/pipeline/tone.py`).
7. **Spots black-and-white opportunities:** pools of light in deep shadow with little colour story. Those photos also get a black-and-white version in `Edits/Black & White/` (`rawsmith/pipeline/bw.py`).
8. **Calms red skin and retouches portraits** (skin, eyes, teeth). Skin is eased only when a face is redder than faces in the training edits (`rawsmith/pipeline/skin.py`). The whites of the eyes get lighter and lose their colour cast (`rawsmith/pipeline/eyes.py`).
9. **Writes JPEGs** with the original EXIF.
10. **Suggests better framing:** straightens small tilts when the walls in the photo agree, and crops by general rules of composition. Portraits put the eyes near the upper third; photos with no lead person are cropped only when a scoring model clearly prefers it. A crop never cuts into a person and never changes the aspect ratio. Framed versions go to `Edits/Framed/`, beside the full photos (`rawsmith/pipeline/framing.py`).

## Profiles

Profiles live in `configs/`. The CLI uses `recover_v1` unless `--profile` says otherwise.

| Key | What it does |
|---|---|
| `checkpoint` | The trained style model |
| `mood` | Look preset: `natural`, `moody warm`, `bright airy`, `moody teal`, `golden`, or `auto` |
| `recover_highlights` | RAW-side highlight pull, 0 to 1 |
| `highlight_detail` | Detail kept in sunlit buildings and other bright backgrounds, 0 to 1 |
| `highlights` | Output-side highlight pull on bright scenes, kept off people |
| `texture` | Fine local contrast; 0.3 matches the training edits |
| `series_exposure` | How far each photo moves toward its series' brightness, 0 to 1 |
| `vignette` | Corner darkening at full need; 0.15 by default |
| `black_and_white` | Also write black-and-white versions of the best candidates |
| `framing` | Also write straightened and cropped versions of the photos that gain from it |
| `creative_look`, `creative_strength` | A `.cube` look on top, from `configs/looks/` |
| `eye_whites` | How far the whites of the eyes are lightened and neutralised, 0 to 1 |
| `memory_share` | Share of the free RAM a run may use, 0.5 by default; it sets how many photos run at once |
| `retouch` | Portrait retouch strength, 0 to 1 |

## Models

`rawsmith setup` puts these in `weights/` and `checkpoints/`:

| Model | Source | Licence |
|---|---|---|
| Style model (`checkpoints/regions/last.pt`) | This repo's GitHub release, trained on the author's own RAW and edit pairs | GPL-3.0, like the code |
| SegFormer-B2 ADE20K (sky and person maps) | Hugging Face `nvidia/segformer-b2-finetuned-ade-512-512`, downloaded on your machine | NVIDIA Source Code License, non-commercial use |
| YuNet face detector | OpenCV Zoo, mirrored in the release | MIT |
| MediaPipe Face Landmarker | Google, mirrored in the release | Apache-2.0 |
| EasyPortrait skin and teeth segmentation | ONNX export, mirrored in the release | Apache-2.0 |
| CLIP ViT-L/14 (judges crops, 1.7 GB) | Hugging Face `openai/clip-vit-large-patch14`, downloaded on your machine | MIT |
| LAION aesthetic predictor (head on CLIP) | GitHub `christophschuhmann/improved-aesthetic-predictor`, downloaded on your machine | Apache-2.0 |

## Training your own style

Pairs are your RAW files and your finished edits with the same file name.

```sh
.venv/bin/python -m rawsmith.data_prep.build_dataset PAIRS_CSV PAIRS_DIR DATASET
.venv/bin/python -m rawsmith.training.train_lut DATASET checkpoints/NAME --arch local
.venv/bin/python -m rawsmith.training.evaluate DATASET checkpoints/NAME/last.pt --split test
```

The shipped model adds two stages on top: `--moods` (look presets from clustering each edit's look) and `--regions` with `--init` from that model (separate sky, people and background grids, trained on SegFormer maps in `DATASET/regions/`). The scripts that make those inputs are not in the repo yet; `LEDGER.md` describes them. Shoots are split whole into train, validation and test, so photos from one shoot never leak between them. `LEDGER.md` records how the current model was built, what was measured and what was tried and dropped.

## Requirements

macOS on Apple silicon (the grade runs on the GPU through PyTorch MPS), Python 3.11 through `uv`, and `exiftool`.

## Licence

GPL-3.0-or-later. See `LICENSE`.
