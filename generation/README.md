# Rebuilding the forged benchmark (603 videos, 201 scene groups)

The source datasets (LASIESTA, ShanghaiTech, CDnet2014, Street Scene, SBI2015) are
**not redistributed** — each has its own licence. This folder contains everything
needed to regenerate the benchmark from the original downloads (see
[`../data/download.md`](../data/download.md)).

```
original clip (pristine) ──► object mask ──► ProPainter ────────┐
                                        └──► MiniMax-Remover ───┤
                                                                ├─► codec control (encode.sh) ─► pre-roll extension
pristine ──────────────────────────────────────────────────────┘
```

Each scene group = 1 pristine + 1 ProPainter + 1 MiniMax-Remover video, all of the
same clip, same resolution, same codec. The complete list, with frame ranges and
forged-frame counts, is [`../data/scenes.csv`](../data/scenes.csv).

| Step | Folder | What it does |
|---|---|---|
| 1. Clips | `01_clips/` | Cuts fixed windows from the source sequences (e.g. SBI: consecutive 81-frame clips `clip00 = frames[0:81]`, `clip01 = frames[81:162]`, ...; LASIESTA: native sequence to mp4). |
| 2. Masks | `02_masks/` | Object masks from each dataset's **official per-frame ground-truth segmentation** (LASIESTA, SBI, CDnet `groundtruth/`); `make_masks*.py` build masks by differencing against the dataset's clean background frame where that was needed. |
| 3. ProPainter | `03_inpaint_propainter/` | [ProPainter](https://github.com/sczhou/ProPainter) @ `e870e79` (2025-02-19), `--height 240 --width 320 --subvideo_length 50 --fp16`. |
| 4. MiniMax-Remover | `04_inpaint_minimax/` | [MiniMax-Remover](https://github.com/zibojia/MiniMax-Remover) @ `28e12b4` (2025-07-27), working resolution 832x480, same masks as ProPainter. |
| 5. Codec control | `05_codec_control/`, [`encode.sh`](encode.sh) | **Every** video (all three variants and masks) re-encoded identically: H.264 (libx264), CRF 23, 24 fps, GOP 24, yuv420p. |
| 6. Pre-roll extension | `06_preroll_extension/` | Prepends up to 100 genuinely clean frames taken from the *continuous original recording* before the manipulation (ShanghaiTech 90→190 frames, CDnet, Street Scene, SBI), so every forged video has clean frames. LASIESTA cannot be extended (the full recording is already used). Masks are zero-padded accordingly. |
| 7. Fixes | `07_fixes/` | Corrections applied before the final features were extracted (see below). |

## Preprocessing exceptions

* **35 CDnet ProPainter videos were bicubically upscaled** from ProPainter's 320x240
  working resolution to the scene's native resolution, so that pristine, ProPainter and
  MiniMax videos of a scene share one resolution (`07_fixes/fix_cdnet_propainter_resolution.py`,
  `07_fixes/reextract_cdnet_propainter_fix.py`). The exact list with target
  resolutions is [`../data/preprocessing_exceptions.csv`](../data/preprocessing_exceptions.csv).
* ShanghaiTech MiniMax outputs that had been written at 10 fps were re-generated /
  re-encoded at 24 fps (`07_fixes/fix_shanghaitech_minimax_10fps_bug.py`,
  `reencode_shanghaitech_minimax_fixed.py`); Street Scene likewise
  (`04_inpaint_minimax/fix_streetscene_codec_46.py`).
* CDnet `canoe` / `fountain01` splice fix: `06_preroll_extension/fix_cdnet_canoe_fountain01_splice.py`.
* Street Scene Train026/027/031 and the SBI `clip00` clips have no recorded frames
  before the manipulation, so they are not extended.

## Paths

The scripts are the exact versions that produced the paper's data. Instead of the
original server's absolute paths they read two environment variables, and stop with a
message if a variable is not set:

| Variable | Used by | Points to |
|---|---|---|
| `DATA_ROOT` | `01_clips/*.sh`, `01_clips/add_caviar1_clips.py`, `03_inpaint_propainter/*.sh` | where the **original downloads** and the ProPainter checkout live |
| `PROJECT_ROOT` | every other `*.py` in this folder and `../feature_extraction/provenance/` | the **working directory** for masks, inpainted clips, codec-controlled and extended videos |

```bash
export DATA_ROOT=/data/cif_raw        # original datasets + ProPainter
export PROJECT_ROOT=/data/cif_work    # everything the pipeline writes
bash generation/01_clips/split_all_lasiesta.sh
python generation/02_masks/build_lasiesta_masks.py
```

Sub-directories the scripts expect (create them, or symlink your own layout to these names):

```
$DATA_ROOT/
├── datasets/LASIESTA/                       # official LASIESTA sequences
├── datasets/CDnet2014/prepared_test/        # CDnet2014 categories/<scene>/input + groundtruth
├── datasets/SBI2015/raw/dateset/            # SBI2015 sequences + <seq>_masks/
└── inpainting_project/ProPainter/           # ProPainter checkout @ e870e79
$PROJECT_ROOT/
├── models/MiniMax-Remover/                  # MiniMax-Remover checkout @ 28e12b4
├── dataset2_extracted/LASIESTA_raw/LASIESTA # LASIESTA sequences + GT (masks, MiniMax)
├── dataset99/CDnet_extracted/CDnet2014      # CDnet2014 extracted (MiniMax, pre-roll)
├── dataset_add/shanghaitech_testset         # ShanghaiTech test videos + masks
├── dataset_add/streetscene_testset          # Street Scene clips
├── newdata/StreetScene.zip                  # Street Scene original download (pre-roll)
├── raw/dateset                              # SBI2015 sequences + masks (masks, pre-roll)
├── newladata/                               # generated: masks, LASIESTA clips
├── all_datasets_final/                      # generated: inpainted clips
├── codec_controlled_datasets/               # generated: H.264 CRF 23 / GOP 24 / 24 fps videos
└── dataset_add/<dataset>_extended/          # generated: pre-roll-extended videos (final benchmark)
```

Notes:

* GPU indices inside the scripts are those of the original server; change them for your machine.
* Scripts that reuse project code import it from this repository (`src/core/`,
  `feature_extraction/`), so no other folder is needed.
* Frame-level features for the regenerated videos are extracted with
  [`../feature_extraction/`](../feature_extraction/) (`provenance/build_mirrors_and_rows.py`
  is the as-run driver).
