# Source datasets

The benchmark is built from five public surveillance datasets plus one external test set.
**None of their videos (or videos derived from them) are redistributed here**: please
obtain them from the original providers under their licences and regenerate the forged
clips with [`../generation/`](../generation/).

| Domain | Dataset | Where to get it | Used | Scene groups |
|---|---|---|---|---|
| `lasiesta` | LASIESTA (GTI-UPM) | https://www.gti.ssr.upm.es/data/lasiesta_database | indoor/outdoor sequences + official GT masks | 48 |
| `shanghaitech` | ShanghaiTech Campus | https://svip-lab.github.io/dataset/campus_dataset.html | source `.avi` training videos (pre-roll taken from these) | 21 |
| `cdnet` | CDnet2014 (changedetection.net) | http://changedetection.net/ | `input/` frames + `groundtruth/` masks | 44 |
| `streetscene` | Street Scene (MERL) | https://www.merl.com/research/highlights/video-anomaly-detection | Train sequences | 46 |
| `sbi` | SBI2015 (Scene Background Initialization) | https://sbmi2015.na.icar.cnr.it/SBIdataset.html | sequences + GT masks | 42 |
| (external) | IITB-Corridor | https://rodrigues-royston.github.io/Multi-timescale_Trajectory_Prediction/ | external test only, not in the main tables | – |

Exact scene / clip identifiers, frame ranges and forged-frame counts for all
603 videos (201 scene groups × {pristine, ProPainter, MiniMax-Remover}) are in
[`scenes.csv`](scenes.csv). The 35 videos that needed a bicubic resolution fix are
in [`preprocessing_exceptions.csv`](preprocessing_exceptions.csv).

## Derived-data archive (available from the corresponding authors on request)

Only material derived by us that does not contain the source imagery:

| Path | Content |
|---|---|
| `data/features/frame_features.csv` | per-frame hand-crafted features + labels for all 603 videos (input of every branch) |
| `data/predictions/da_onoff_35d/` | stored per-branch LODO scores (6 seeds × 5 domains, with/without DA) + Source-CDF references — reproduces every LODO number of the paper on CPU |
| `data/splits/` | (also in this repository) explicit scene-group lists for every protocol and seed |

> The CNN-TCN and Patch-MIL branches read video frames, so **retraining** them requires the
> regenerated videos under `data/videos/<dataset>/<case>.mp4`. Recomputing the paper tables
> from stored predictions does not.
