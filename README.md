# Surveillance-InpaintFusion

Source-Referenced Multi-Cue Fusion for Surveillance Video Inpainting Detection

Songhye Kim, Hagyeong Kim, Dan Dongseong Kim, Jihyeon Ryu, and Cheolsoo Park

This repository contains the implementation of a frame-level detector for object removal through video inpainting in surveillance footage. The detector operates on the observed video without requiring the original recording or a manipulation mask at inference time.

## Method

![Framework architecture](assets/architecture.png)

The framework combines five forensic branches: statistical features, compression features, spatiotemporal residual maps, local patch evidence, and temporal-frequency features. Each branch produces a frame-level score. Scores are mapped to frozen source-only out-of-fold empirical CDF references, averaged with equal weights, and smoothed using an asymmetric exponential moving average (rise = 1.0, decay = 0.01). The reference distributions remain fixed during supervised target adaptation.

The framework is intended for offline forensic analysis. Although the final smoothing step is causal, feature extraction uses centered temporal windows and clip-level statistics.

## Installation

```bash
conda create -n cif python=3.10 -y
conda activate cif
pip install -r requirements.txt
```

## Inference

```bash
python inference/run_inference.py --video path/to/clip.mp4 --domain sbi --out-csv scores.csv
```

Supported domains: `lasiesta`, `shanghaitech`, `cdnet`, `streetscene`, `sbi`. Use `--zero-shot` for the non-adapted checkpoint. The included checkpoints are in-domain demonstration models (seed 0, 70/15/15 split), not the LODO evaluation models. Output columns are `frame`, `score`, and `flagged`.

## Data

The benchmark comprises 201 scenes, 603 videos and 130,625 labeled frames from LASIESTA, ShanghaiTech, CDnet2014, StreetScene and SBI. Manipulated variants were generated using ProPainter and MiniMax-Remover.

Source videos, manipulated videos and masks are not distributed here. See [dataset sources](data/download.md), [data layout](data/README.md), and [data usage terms](DATA_LICENSE.md). Scene lists, preprocessing exceptions and split manifests are included. The feature and stored-prediction archive is not included; contact the authors for access. Alternatively, use the generation and feature extraction scripts to rebuild the inputs.

Set `CIF_DATA_ROOT` to the data directory if it is outside the repository.

## Evaluation

Scene groups are separated across training, adaptation and evaluation partitions. The LODO protocol uses four source domains and a held-out domain split into labeled adaptation groups (20%) and evaluation groups (80%). The pooled and in-domain protocols use 70/15/15 splits. Results below are from the supplied experiment records (six seeds).

| Protocol | Macro ROC-AUC (mean ± SD) |
|---|---:|
| LODO, zero-shot | 0.7118 ± 0.0081 |
| LODO, target adaptation | 0.8269 ± 0.0094 |
| Pooled | 0.8750 ± 0.0546 |
| In-domain | 0.8867 ± 0.0228 |

Check the supplied split manifests:

```bash
python tools/check_split_overlap.py
```

With the feature and prediction archive available, recompute the stored-score analyses:

```bash
bash reproduce_paper.sh
```

To retrain, prepare the feature CSV and codec-controlled videos as described in `data/README.md`.

```bash
python experiments/run_da_onoff_35d.py --seeds 0 1 2 3 4 5
python experiments/run_pooled_asym.py --seeds 0 1 2 3 4 5
python experiments/run_indomain_asym.py --seeds 0 1 2 3 4 5
```

For a smaller LODO run, use `--domains sbi --seeds 0`. Training requires substantially more host memory than inference. Hyperparameters are documented in `configs/hyperparameters.yaml`.

## Repository structure

| Directory | Contents |
|---|---|
| `src/` | Branch models, training utilities, fusion and metrics |
| `feature_extraction/` | Frame-level forensic feature extraction |
| `generation/` | Benchmark construction and codec control |
| `experiments/` | Evaluation and ablation scripts |
| `inference/` | Video scoring |
| `checkpoints/` | In-domain demonstration models |
| `configs/` | Experiment settings |
| `data/` | Scene lists and split manifests |
| `results/` | Stored evaluation summaries |
| `tools/` | Dataset and split checks |

## Limitations

Evaluation covers two inpainting generators. Generalization to unseen generators and additional transmission or transcoding distortions has not been established. Target adaptation requires labeled scenes, and slow score decay can prolong false alarms.

Publication details will be added when available.

Copyright (c) 2026 Songhye Kim, Hagyeong Kim, Jihyeon Ryu, Cheolsoo Park
