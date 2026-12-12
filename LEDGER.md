# rawsmith dev ledger

Working log for whoever builds on this next. Facts, numbers and decisions; newest at the bottom of each section.

## Goal

Grade a whole shoot from RAW in the author's own Lightroom style: rich, creative colour, subjects separated from the background, highlights pulled down hard with texture kept, sets that read evenly. No burned faces or skies.

## How the shipped model was built

- **Pairs:** 11,128 RAW and edit pairs found across the author's archive; 928 picked for training by aesthetic score, at most about three per scene. Aligned to the edit (`data_prep/build_dataset.py`), 768 px short edge, 16-bit linear input.
- **Split by shoot:** train 786, validation 80, test 62. The test set is one whole shoot.
- **Model:** image-adaptive 3D LUT (3 basis LUTs, 33 nodes, log-encoded input) plus a bilateral grid (16x16x8 cells of 3x4 colour transforms), HDRNet-style (`models/local_grade.py`).
- **Moods:** 5 looks from k-means on each edit's look relative to a neutral render: moody warm, bright airy, moody teal, natural, golden. Each has its own residual LUT (trained at 10x the learning rate) and a grid embedding. A look picker could not beat always-natural on held-out picks (31/70 against 29/70), so `natural` is the default.
- **Regions:** SegFormer-B2 ADE20K gives sky (class 2) and person (class 12) maps; three grids (background, sky, person) blend by those maps. Initialised so the expanded model starts identical (max difference 1.2e-7).
- **Test colour error (Delta E 2000):** local 10.19, + render fixes 9.83, moods 9.48, regions 9.44 (evaluator without clipping); 9.673 with highlight recovery and texture (clipped evaluator, baseline 9.736 on the same evaluator).

## Render-only steps (training is unchanged by these)

- **Headroom decode** (`data_prep/raw_decoder.py`): rawpy's default decode clipped red and blue at white balance before the sensor clipped. On one photo the sensor had 0.0% clipped red, the decode 13.0%. Now decoded in camera space with no clipping, rebuilt where the sensor clipped, converted with the camera matrix (mean difference from the old decode on normal pixels about 0.0001), capped at 4x white.
- **Clipped-channel rebuild:** channel trust fades from 75% to 97% of the clip level; colour comes from bright, even, unclipped areas, split into families from warm to cool; each pixel takes the close ones that also explain what it still shows (a clipped channel must come out at least at the clip). Very bright areas fade toward their brightest channel, and fully where no channel is left.
- **Highlight recovery** (`models/recovery.py`): guided-filter base of log luma, base above 0.5 linear compressed toward 0.92, detail kept.
- **Highlight detail** (`keep_detail` in `models/recovery.py`): the LUT clamps at 1.0 while sunlit marble reaches about 2.0, so stone came out flat and pink. Background and sky are pulled down before the LUT on a wide edge-aware base, then blended with a neutral render. It runs only when bright background covers more than 1% of the frame, and fades out when bright sky covers 1 to 4%.
- **Highlight guard:** global gain search so the 99th percentile stays at or below 0.95 and the median at or below 0.55. It must judge on the clamped thumbnail; seeing the extra range dropped gain to its 0.35 floor and darkened whole photos.
- **Texture** 0.3, tuned on validation: midtone texture against the author's edits 0.65 to 0.82, bright areas 0.75 to 0.91.
- **Series exposure** 0.7 (`pipeline/series.py`): series by 90 s gaps and light jumps over 1.5 EV. Matches final graded brightness, not camera exposure (matching camera exposure made the spread worse, 8.0 to 9.2). Spread inside series 7.2 to 2.2 on 0-255. Raising stops when the burned share would grow by more than 25%.
- **Vignette** 0.15, keeps mean brightness, spares highlights, kept off people, shared per series. Validation 11.81 to 11.70, test 9.67 to 9.72 (the test shoot has no vignette in its edits). The author's vignette is mostly a per-shoot choice (spread between shoots 0.117, inside a shoot 0.073).
- **Skin redness** (`pipeline/skin.py`): faces came out at a median Lab a* of 23 against 17 in 537 faces of the author's edits. Switching steps off showed about two thirds of the excess in the learned base LUT, the rest in the look at strength 3 and the grids; highlights and texture add none. Skin on people is eased toward 18, after which the median is 18.2. This corrects the output; the cure is training with a skin term.
- **Eye whites** (`pipeline/eyes.py`): the landmark outline covers lids and lashes too, so the sclera is picked inside it as the lighter, low-colour part. Lightness up to +28%, less for whites already above L 45 and none above 75; colour down to 35%. Iris markers are unreliable on steep views, so the iris is told apart by lightness. Skipped: the far eye on a face turned away, closed eyes (no iris at least 7 L darker than the white) and sunglasses. Checked on all 80 photos with faces.
- **Framing** (`pipeline/framing.py`): general composition, not the author's crops. Turns of 0.5 to 3 degrees, when leaning walls agree with each other and on both sides of the frame; level lines only back walls up, because alone they follow roads and quays. Portraits: eyes to 0.34 of the height, body to a third or the middle. Other photos: 41 same-shape crops scored by the LAION predictor, taken when one beats the whole photo by 0.227. No crop may cut a person, move an edge up against one, change the aspect ratio or keep more than 87% of the area. People are found on the finished picture, because the RAW-side map missed a dark, blurred head. A face counts only away from the sides and in the upper 60% of its body: the detector took a passenger's hands for one. Others whom the frame already cuts off (other passengers on a boat) may be cropped out whole; if they cannot, a scene stays uncropped, because a crop would only make them larger. On the 227-photo shoot it frames 76 photos: 44 cropped, 32 only straightened; all were looked at. Photos near a threshold can flip between runs that differ by rounding alone.
- **Black and white:** score = low-key share - 2.5 x colour story (90th-percentile chroma) - 0.5 x flat grey share + 0.1; best of each series if over 0.1, at most 5% of a shoot. Calibrated by eye; only one black-and-white edit exists in the training set.

## Speed and memory

- A 227-photo, 33 MP shoot takes 398 s with 3 photos at once and peaks at 16 GB (M5 Max, 64 GB).
- The render was held back by whole-image temporaries of 130 to 400 MB each, not by arithmetic. Full-size steps now run in row strips, the GPU grades one frame at a time in 256-row bands, and the series pass reuses its analysis.
- A run costs about 4 GB plus 4 GB per photo in flight. `pipeline/memory.py` sizes it to half the free RAM and holds back new photos while the machine is short.
- Compare outputs before dithering: error diffusion turns rounding changes into differences of up to 19 levels.

## Tried and dropped

- rawpy Blend highlight mode: pale arc across bright skies. Reconstruct mode: purple and yellow patches.
- Switching rebuild rules by which channels clipped: patchy skin. Weighting borrowed colour toward the brightest neighbours: teal sky arc. Fading toward the channel mean: lowered blue below its clip.
- Favourite-weighted training (6x, 40x): no colour gain.
- Output-side highlight pull on skin: matte, foundation-like faces. It now skips people, with the person map snapped to picture edges (guided filter); the raw map left a bright halo around hair.
- Borrowing colour from whatever unclipped pixel is nearest: a blown sky picked up the walls below it and banded cyan and pink.
- Highlight detail on every frame: glow on a white wall beside a dark shirt, outlines around blurred trees, smudges in pale skies beside blurred heads. No base setting removed the outlines, nor did local Laplacian filtering; limiting it to sunlit scenes did.
- Half-resolution skin smoothing: up to 20 levels off on a few face pixels.
- Straightening by more than 3 degrees: levelled a sloping bridge and an arch. 4:5 crops for tall portraits: the author wants the shape kept.
- TOPIQ as a second judge of crops: non-commercial licence, and it barely agreed with the LAION predictor (correlation 0.23).
- A finishing step (contrast and saturation curve): the author called it burned.

## Verified vs not verified

- Verified on one 227-photo shoot: 0 burned photos, exposure matches the approved version within 10 levels on most photos, arm and sky gradients smooth at 1:1.
- Not verified: the headroom decoder on the test split (the archive drive was offline); the highlight detail step on the test split or on any other shoot; black-and-white picks against the author's taste; the creative `.cube` looks beyond one shoot.

## Next steps

- Retrain with skin scored on its own, then check whether the skin step still has work to do.
- Move the region-map and mood-clustering scripts into the repo.
- Colour strength is still below the author's (chroma 7.6 against 13.7 on the test split), and the engine runs about 6 L darker in the centre than the author's edits.

## Gotchas

- Keep all GPU work behind the grader's lock. A full run died without a message while one thread analysed a frame and another graded; with the lock the same run finished. The cause was not proven.
- Numba caches compiled functions by module name; after renaming the package, delete `__pycache__` or worker processes fail with the old module name.
- A worker pool needs a `__main__` guard in scripts, and scripts that start workers cannot run from stdin.
- The grader's analysis step (1/8 of full size) is a parameter; small previews need step 1 or the model sees a 64 px thumbnail.
