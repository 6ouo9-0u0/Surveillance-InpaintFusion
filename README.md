<div align="center">

# Surveillance-InpaintFusion

### Source-Referenced Multi-Cue Fusion for Surveillance Video Inpainting Detection

**Songhye Kim · Hagyeong Kim · Dan Dongseong Kim · Jihyeon Ryu · Cheolsoo Park**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E8B57?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-007808?style=for-the-badge&logo=ffmpeg&logoColor=white)
![Conda](https://img.shields.io/badge/Conda-44A833?style=for-the-badge&logo=anaconda&logoColor=white)

![Task](https://img.shields.io/badge/Task-Video%20Inpainting%20Detection-blue)
![Domain](https://img.shields.io/badge/Domain-Digital%20Forensics-purple)
![Datasets](https://img.shields.io/badge/Datasets-5-orange)
![Evaluation](https://img.shields.io/badge/Evaluation-6%20Seeds-teal)

[Overview](#overview) •
[Framework](#framework) •
[Installation](#installation) •
[Inference](#inference) •
[Datasets](#datasets) •
[Results](#experimental-results) •
[Reproduction](#reproduction)

</div>

---

## Overview

Surveillance-InpaintFusion is a multi-cue forensic framework for detecting object removal through video inpainting in surveillance footage.

The framework integrates complementary forensic evidence with source-referenced score normalization and temporal fusion to produce frame-level manipulation scores.

- **Blind Detection** — No original recording or manipulation mask required at inference time.
- **Multi-Cue Analysis** — Five complementary forensic branches.
- **Source-Referenced Fusion** — Frozen source-only empirical CDF references.
- **Cross-Domain Evaluation** — Zero-shot and supervised target adaptation protocols.
- **Frame-Level Localization** — Temporal identification of suspicious frames.

## Framework

<div align="center">

<img src="assets/architecture.png" width="100%" alt="Surveillance-InpaintFusion Architecture">

<p><em>Overview of the proposed source-referenced multi-cue fusion framework.</em></p>

</div>

### Forensic Branches

| Branch | Forensic Evidence |
|:---|:---|
| Statistical | Frame-level statistical characteristics |
| Compression | Compression-related inconsistencies |
| Spatiotemporal | Spatiotemporal residual maps |
| Local Patch | Local manipulation evidence |
| Temporal-Frequency | Temporal and frequency-domain characteristics |

Each branch produces a frame-level score. The scores are mapped to frozen source-only out-of-fold empirical CDF references and combined through equal-weight fusion.

Temporal smoothing is performed using an asymmetric exponential moving average (EMA).

| Parameter | Value |
|:---|:---:|
| Fusion weights | Equal |
| EMA rise | 1.0 |
| EMA decay | 0.01 |
| Reference distribution | Source-only empirical CDF |

The reference distributions remain fixed during supervised target adaptation. The framework is designed for offline forensic analysis, using centered temporal windows and clip-level statistics during feature extraction.

## Installation

Clone the repository:

```bash
git clone https://github.com/6ouo9-0u0/Surveillance-InpaintFusion.git
cd Surveillance-InpaintFusion
```

Create the environment and install dependencies:

```bash
conda create -n cif python=3.10 -y
conda activate cif
pip install -r requirements.txt
```

## Inference

Run frame-level detection on a surveillance video:

```bash
python inference/run_inference.py \
    --video path/to/clip.mp4 \
    --domain sbi \
    --out-csv scores.csv
```

For zero-shot inference:

```bash
python inference/run_inference.py \
    --video path/to/clip.mp4 \
    --domain sbi \
    --zero-shot \
    --out-csv scores.csv
```

### Supported Domains

`lasiesta` · `shanghaitech` · `cdnet` · `streetscene` · `sbi`

### Output

| Column | Description |
|:---|:---|
| `frame` | Frame index |
| `score` | Frame-level manipulation score |
| `flagged` | Binary detection result |

The included checkpoints are in-domain demonstration models trained using seed 0 and a 70/15/15 split. They are separate from the LODO evaluation models.

## Datasets

<div align="center">

![Scenes](https://img.shields.io/badge/Scenes-201-2563EB?style=for-the-badge)
![Videos](https://img.shields.io/badge/Videos-603-0891B2?style=for-the-badge)
![Frames](https://img.shields.io/badge/Labeled%20Frames-130625-059669?style=for-the-badge)

</div>

The benchmark is constructed from five surveillance video datasets.

| Dataset | Domain Identifier |
|:---|:---|
| LASIESTA | `lasiesta` |
| ShanghaiTech | `shanghaitech` |
| CDnet2014 | `cdnet` |
| StreetScene | `streetscene` |
| SBI | `sbi` |

### Inpainting Generators

![ProPainter](https://img.shields.io/badge/ProPainter-Video%20Inpainting-6366F1?style=flat-square)
![MiniMax](https://img.shields.io/badge/MiniMax--Remover-Object%20Removal-6366F1?style=flat-square)

Manipulated video variants are generated using ProPainter and MiniMax-Remover.

Source videos, manipulated videos, and masks are not distributed with this repository.

- [Dataset Sources](data/download.md)
- [Data Preparation](data/README.md)
- [Data Usage Terms](DATA_LICENSE.md)

Scene lists, preprocessing exceptions, and split manifests are provided. The feature and stored-prediction archive is available upon request from the authors. Alternatively, the inputs can be reconstructed using the provided generation and feature extraction scripts.

## Experimental Results

Frame-level detection performance across six random seeds.

<div align="center">

| Evaluation Protocol | Macro ROC-AUC ↑ |
|:---|:---:|
| LODO — Zero-shot | 0.7118 ± 0.0081 |
| LODO — Target Adaptation | 0.8269 ± 0.0094 |
| Pooled | 0.8750 ± 0.0546 |
| In-domain | **0.8867 ± 0.0228** |

</div>

### Evaluation Protocols

| Protocol | Configuration |
|:---|:---|
| LODO | Four source domains and one held-out target domain |
| Target Adaptation | 20% labeled target scene groups |
| Target Evaluation | Remaining 80% target scene groups |
| Pooled | 70/15/15 split |
| In-domain | 70/15/15 split |

Scene groups are separated across training, adaptation, and evaluation partitions.

## Reproduction

### 1. Data Preparation

Prepare the feature CSV and codec-controlled videos following [data/README.md](data/README.md).

If the data directory is located outside the repository, configure the data root:

```bash
export CIF_DATA_ROOT=/path/to/data
```

### 2. Split Verification

```bash
python tools/check_split_overlap.py
```

### 3. Stored-Score Evaluation

With the feature and stored-prediction archive available:

```bash
bash reproduce_paper.sh
```

### 4. Model Training and Evaluation

**LODO**

```bash
python experiments/run_da_onoff_35d.py --seeds 0 1 2 3 4 5
```

**Pooled**

```bash
python experiments/run_pooled_asym.py --seeds 0 1 2 3 4 5
```

**In-domain**

```bash
python experiments/run_indomain_asym.py --seeds 0 1 2 3 4 5
```

For a smaller LODO experiment:

```bash
python experiments/run_da_onoff_35d.py --domains sbi --seeds 0
```

Training requires substantially more host memory than inference.

Experiment configurations and hyperparameters are available in [configs/hyperparameters.yaml](configs/hyperparameters.yaml).

## Repository Structure

```text
Surveillance-InpaintFusion/
├── assets/                 # Framework illustrations
├── checkpoints/            # Demonstration models
├── configs/                # Experiment configurations
├── data/                   # Dataset information and splits
├── experiments/            # Evaluation and ablation
├── feature_extraction/     # Forensic feature extraction
├── generation/             # Benchmark construction
├── inference/              # Frame-level inference
├── results/                # Experimental summaries
├── src/                    # Core framework and models
├── tools/                  # Verification utilities
├── reproduce_paper.sh      # Reproduction script
├── requirements.txt        # Dependencies
└── README.md
```

## Publication

**Source-Referenced Multi-Cue Fusion for Surveillance Video Inpainting Detection**

Songhye Kim, Hagyeong Kim, Dan Dongseong Kim, Jihyeon Ryu, and Cheolsoo Park.

Publication details and citation information will be updated when available.

---

<div align="center">

**Surveillance-InpaintFusion**

Digital Forensics · Video Integrity · Multimedia Security

Copyright © 2026 Songhye Kim, Hagyeong Kim, Jihyeon Ryu, Cheolsoo Park

</div>
