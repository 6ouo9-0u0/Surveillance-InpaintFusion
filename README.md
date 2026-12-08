<div align="center">

# 📹 Surveillance-InpaintFusion

### Source-Referenced Multi-Cue Fusion for Surveillance Video Inpainting Detection

**Songhye Kim<sup>1</sup> · Hagyeong Kim<sup>1</sup> · Jihyeon Ryu<sup>1</sup> · Dan Dongseong Kim<sup>2</sup> · Cheolsoo Park<sup>1</sup>**<br>
<sup>1</sup>Kwangwoon University, Seoul, Republic of Korea &nbsp;·&nbsp; <sup>2</sup>University of Queensland, Brisbane, Australia

[![Manuscript](https://img.shields.io/badge/Manuscript-Research%20manuscript-525252)](#-citation)
[![Benchmark](https://img.shields.io/badge/Benchmark-603%20video%20variants%20(reported)-2ea44f)](#-the-benchmark)
[![LODO AUC](https://img.shields.io/badge/LODO%20macro%20AUC-0.827-8a2be2)](#-results)
[![Model](https://img.shields.io/badge/Model-9.1%20MB-0aa5a5)](#-efficiency)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#%EF%B8%8F-installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](#%EF%B8%8F-installation)
[![License: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)

*Which frames of this surveillance clip had a person or object erased?*<br>
*Answered per frame from the video alone: no mask, no original recording, no generator label.*

</div>

<p align="center">
  <img src="assets/threat_model.png" width="760" alt="Threat model: archived CCTV footage is altered by object-removal inpainting and re-encoded; the detector scores every frame from the observed video only">
</p>

---

## ✨ Highlights

| | |
|---|---|
| 🧩 **Five forensic cues, five small learners** | Statistical, compression (PRNU / blockiness), residual, local-patch and temporal-frequency evidence. Each has its own LightGBM or compact neural model, with no shared backbone. |
| 📏 **Source-CDF calibration** | Each branch score is replaced by its percentile in a *frozen, source-only out-of-fold* reference. Trees, CNNs and MIL heads then share one scale, and target scores never enter the reference. |
| 📈 **Asymmetric EMA** | The score rises immediately and decays slowly (α↑ = 1.0, α↓ = 0.01), reset per video. Measured cost is **≈ 1.1 µs / frame**. |
| 🎯 **Supervised target-domain adaptation (DA)** | Each branch is updated using limited labeled scene groups of a new surveillance domain. Adapting all five branches takes **4.4 s** in the reported cached-input SBI-fold benchmark; calibration references, fusion weights, and EMA remain fixed. |
| 🪶 **Tiny deployable model** | **≈ 52 k neural parameters** plus two LightGBM ensembles. The full adapted artifact, including the CDF references, is **9.1 MB**. |

<div align="center">

| LODO macro AUC (with DA) | LODO without DA | Pooled 70/15/15 | In-domain | Model size |
|:---:|:---:|:---:|:---:|:---:|
| **0.8269 ± 0.0094** | 0.7118 ± 0.0081 | 0.8750 ± 0.0546 | 0.8867 ± 0.0228 | **9.1 MB** |

</div>

---

## 🧭 Method

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Five evidence branches, source-only OOF CDF references, branch-specific target adaptation, equal-weight fusion and case-wise asymmetric EMA">
</p>

```
p̂_t = EMA_asym(  (1/5) · Σ_b  F̂_b^S( r_b,t )  )      F̂_b^S: frozen CDF of branch b's source-only OOF scores
```

1. **Evidence branches:** five learners each produce a raw frame score `r_b,t`.
2. **Source-CDF calibration:** `r_b,t` is mapped to its percentile in branch *b*'s source OOF distribution. The reference is built before adaptation and never refitted.
3. **Equal-weight fusion:** the five percentiles are averaged, so there is no target-trained gating network.
4. **Asymmetric EMA:** the fused score is smoothed per video, in frame order.
5. **Target adaptation:**
   - The LightGBM branches get extra boosting trees fitted on the target adaptation groups.
   - The neural branches are fine-tuned from their source weights.

<details>
<summary><b>Branch details (Table 1)</b></summary>

| Branch | Input | Model | Temporal context |
|---|---|---|---|
| Statistical | 17 frame descriptors + 30 clip statistics (47-D) | LightGBM | centred averaging (≤ 6 future frames), full-clip context |
| Compression | 6 PRNU / blockiness features + 30 clip statistics (36-D) | LightGBM | centred averaging, full-clip context |
| Residual | 4 forensic maps → 4 × 32 × 32, clip-wise median/MAD normalisation | CNN (64-D) + 1-D TCN | centred 16-frame window |
| Local patch | full-resolution map crops, 4 × 16 × 16 per patch | shared CNN + top-k MIL (k = 26 of 256) | centred 16-frame window |
| Temporal-frequency | rFFT of 2 patch signals (34-D) + source-standardised activity (1-D) | MLP 35→32→16→1 + top-4 MIL | centred 32-frame window |

The EMA is causal, but feature extraction is **not**: it uses up to 15 future frames (≈ 0.63 s) plus full-clip statistics. The framework therefore targets offline, clip-level forensic examination, not strictly causal live streaming.

</details>

---

## 🗂 The benchmark

**201 surveillance scenes × {pristine, ProPainter, MiniMax-Remover} = 603 videos · 130,625 labelled frames**

| Domain | Scenes | Videos | Negative-labeled frames (y = 0) | Positive-labeled frames (y = 1) | Manipulated |
|---|---:|---:|---:|---:|---:|
| 🏢 LASIESTA | 48 | 144 | 14,788 | 29,576 | 66.7 % |
| 🎓 ShanghaiTech | 21 | 63 | 8,254 | 3,632 | 30.6 % |
| 🌧 CDnet2014 | 44 | 132 | 20,259 | 10,395 | 33.9 % |
| 🚗 StreetScene | 46 | 138 | 16,838 | 8,169 | 32.7 % |
| 🌳 SBI | 42 | 126 | 12,666 | 6,048 | 32.3 % |
| **Total** | **201** | **603** | **72,805** | **57,820** | **44.3 %** |

- 🎞 **Final codec standardization.** Pristine and manipulated clips share the same final encoding settings (H.264 / libx264, CRF 23, 24 fps, GOP 24, yuv420p). This reduces final-format differences but does **not** eliminate differences in earlier processing histories.
  - Spatial size always matches the pristine source.
  - 35 CDnet2014 ProPainter outputs were resized back (bicubic).
- 🏷 **Labels.** A frame is *manipulated* if its object-removal mask has any non-zero pixel. Manipulated clips therefore also contain untouched frames. Masks are used only to make labels, never as detector input.
- 🔒 **Scene grouping.** A pristine clip and its two inpainted variants always fall in the same partition: train, adapt or test.

### 📦 Dataset and reproducibility inputs

**The video dataset is not included in this GitHub repository.** At the time of this README revision, no public download URL for the derived videos, cached features, or LODO branch-score archive has been provided. The directory layout below shows the **expected input files**, not files already available for download. Full numerical reproduction requires access to the corresponding inputs. If an authorized separate archive becomes available, download it and unpack `data/` at the repository root, or set `CIF_DATA_ROOT`.

```
data/
├── videos/<dataset>/<case>.mp4            # 603 codec-controlled clips
├── features/frame_features.csv            # 130,625 rows: case, dataset, frame, gt_label, 22 forensic features
├── splits/split_manifest_70_15_15.json    # pooled 70/15/15 scene-group split
└── predictions/da_onoff_35d/              # stored LODO branch scores (6 seeds × 5 folds) → all LODO tables in ~1 min
```

> **Availability:** No public data archive link is currently provided. Do not interpret the directory listing above as a downloadable release.
>
> ⚠️ The videos are derived from LASIESTA, ShanghaiTech, CDnet2014, Street Scene, and SBI. Redistribution of original or derived footage requires checking the terms of each original dataset and obtaining any necessary permission. The MIT code license does **not** license those videos. Cite the original datasets as well as this work. Add a separate data-use document only after confirming the underlying permissions.

Case naming: `<scene>_PRISTINE`, `<scene>_propainter`, `<scene>_minimax`.

---

## 📊 Results

All numbers are frame-level ROC-AUC, mean ± s.d. over **six seeds**, with scene-group-disjoint splits.

- **Macro** = equal-weight mean over the five domains.
- **Worst** = per-seed minimum domain AUC, averaged over seeds.

### Leave-one-domain-out with matched target-adaptation partitions (Table 4b)

All systems use the **same labeled target-adaptation scene partitions** and the same held-out evaluation groups. External baselines are fine-tuned (FT), while the proposed framework uses continued LightGBM boosting and neural-network fine-tuning for supervised DA. Model-specific postprocessing is retained.

| Held-out domain | ViLocal + FT | MumPy + FT | RelayFormer + FT | **Ours (EMA + DA)** |
|---|---|---|---|---|
| LASIESTA | 0.4788 | 0.7111 | 0.7443 | **0.7912** |
| ShanghaiTech | 0.5077 | 0.6043 | 0.7084 | **0.8372** |
| CDnet2014 | 0.5009 | 0.7809 | **0.7993** | 0.7706 |
| StreetScene | 0.4806 | 0.7409 | 0.8576 | **0.8756** |
| SBI | 0.4448 | 0.9078 | **0.9099** | 0.8597 |
| **Macro** | 0.4826 ± 0.0104 | 0.7490 ± 0.0321 | 0.8039 ± 0.0142 | **0.8269 ± 0.0094** |
| **Worst** | 0.4399 ± 0.0323 | 0.6043 ± 0.0575 | 0.7072 ± 0.0230 | **0.7560 ± 0.0173** |

Ours beats RelayFormer + FT in macro AUC on all 6 seeds (paired t-test p ≈ 0.0024).

<details>
<summary><b>Zero-shot external baselines (Table 4a) and figure</b></summary>

| | VIDNet (ZS) | RelayFormer (ZS) | MumPy (ZS) | Ours (EMA + DA) |
|---|---|---|---|---|
| Macro | 0.6109 ± 0.0095 | 0.7195 ± 0.0101 | 0.6826 ± 0.0155 | **0.8269 ± 0.0094** |
| Worst | 0.5441 ± 0.0247 | 0.6324 ± 0.0228 | 0.5970 ± 0.0465 | **0.7560 ± 0.0173** |

Only *Ours* uses target labels in this panel, so it is a system-level comparison under unequal label budgets.

<p align="center"><img src="assets/lodo_comparison.png" width="95%" alt="Per-domain LODO AUC for zero-shot and fine-tuned baselines vs. the proposed framework"></p>

</details>

### What each component buys (Tables 6 and 8, Fig. 12)

| Setting | Without DA (no target labels) | With DA |
|---|---|---|
| **Full framework** | **0.7118 ± 0.0081** | **0.8269 ± 0.0094** |
| w/o asymmetric EMA | 0.6854 (−0.026, 6/6 seeds) | 0.7901 (−0.037, 6/6) |
| w/o Source-CDF calibration | 0.6776 (−0.034, 6/6) | 0.6736 (**−0.153**, 6/6) |
| best single branch | 0.7012 (temporal-frequency) | 0.7782 (CNN-TCN) |

- **Adaptation** adds **+0.115 macro AUC**, improving all six seeds and every domain.
- **Fusion** beats every single branch on all 6 seeds once the branches are adapted (+0.049 over the best branch).
- **Calibration** matters especially after adaptation in this evaluation. The frozen CDF aligns the scores of the independently adapted branches; the reported ablation compares it with uncalibrated raw-score averaging.

<p align="center"><img src="assets/single_vs_fusion.png" width="520" alt="Single branch vs five-branch fusion heat map"></p>

### Other protocols (Table 7)

| Protocol | Macro AUC |
|---|---|
| Pooled 70 / 15 / 15 (all five domains in training) | 0.8750 ± 0.0546 |
| In-domain 70 / 15 / 15 (+ within-domain adaptation) | 0.8867 ± 0.0228 |

---

## ⚡ Efficiency

| | VIDNet | RelayFormer | MumPy | **Ours** |
|---|---:|---:|---:|---:|
| Neural parameters | 281.8 M | 91.9 M | 272.7 M | **0.052 M** (+ 3.1–4.0 k trees) |
| Serialized model | 1,127 MB | 368 MB | 1,098 MB | **9.1 MB** |

| Stage (ours, SBI fold) | Time |
|---|---|
| Source training + CDF references, per fold (RTX A6000) | ≈ 55 min |
| Target adaptation of all five branches (825 frames) | **4.4 s** |
| Model-only inference (CPU) | 8.1 ms / frame |
| End-to-end, including feature extraction (CPU) | 267 ms / frame (3.7 FPS) |

---

## ⚙️ Installation

**Before running these commands:** replace the repository URL placeholder with the real public URL and check that `requirements.txt` and all referenced Python scripts are actually committed. Dataset-dependent commands will not work until the required inputs are available.

```bash
git clone https://github.com/<your-account>/Surveillance-InpaintFusion.git
cd Surveillance-InpaintFusion
conda create -n cif python=3.10 -y && conda activate cif
pip install -r requirements.txt
python src/paths.py          # checks that data/ is in place
```

- `ffmpeg` comes with `imageio-ffmpeg`.
- Training needs ≈ 1.3 GB GPU memory, plus host RAM for the cached inputs (≈ 67 GB for one LODO fold).
- Inference runs on the CPU.

---

## 🚀 Quick start: score your own video

```bash
python inference/run_inference.py --video path/to/clip.mp4 --domain sbi --out-csv scores.csv
```

- **Output:** one score per frame (`frame, score, flagged`).
- **`--domain`:** selects the named domain checkpoint (`lasiesta`, `shanghaitech`, `cdnet`, `streetscene`, `sbi`); this option does not automatically determine which domain is most similar to the input.
- **`--zero-shot`:** uses the non-adapted model.

> **Checkpoint prerequisite:** The command requires the corresponding checkpoint files. If `checkpoints/` has not been uploaded, the demonstration inference command cannot run as written. When available, the described checkpoints are in-domain demonstration models (seed 0), not the LODO models used for the cross-domain results.

---

## 🔬 Reproducing the paper

Run everything from the repository root.

**Fast path (CPU, once scores are available).** Recompute the LODO summaries from stored branch scores in `data/predictions/`. **This path is not executable with code alone if that score archive is absent.**

```bash
python experiments/paper_tables_lodo.py
```

This prints Tables 4 (Ours column), 5, 6 and 8 and Fig. 12, and writes the Table S1 arrays to `results/paper_tables_lodo.json`.

**Full path (retrain from features).** These commands additionally require the corresponding feature files, scene-group split manifests, dependencies, and sufficiently provisioned compute resources. Verify that every listed script is included in the public release.

| Paper item | Command | Output |
|---|---|---|
| LODO zero-shot & DA, all branches (Tables 4–6, 8, Fig. 12) | `python experiments/run_da_onoff_35d.py --seeds 0 1 2 3 4 5` | `results/da_onoff_35d/` → then `paper_tables_lodo.py` |
| Pooled 70/15/15 (Table 7) | `python experiments/run_pooled_asym.py --seeds 0 1 2 3 4 5` | `results/pooled_asym/` |
| In-domain 70/15/15 (Table 7) | `python experiments/run_indomain_asym.py --seeds 0 1 2 3 4 5` | `results/indomain_asym/` |
| Source-only selection of the EMA rates (no target data) | `python experiments/ema_source_only_selection.py` | `results/ema_source_only_selection.json` |
| Inter-domain correlation (Fig. 9) | `python experiments/domain_correlation.py` | `results/domain_correlation.{json,png}` |
| SHAP of the LightGBM branches (Fig. 10) | `python experiments/compute_lgbm_shap.py` | `results/lgbm_shap_lodo.json` |
| Training & adaptation cost (Table 10) | `python experiments/bench_efficiency_train.py` | `results/bench_efficiency_train.json` |

**Small-scale check:** Use `--domains sbi --seeds 0` where supported to run one LODO fold. Exact matching to the reported scores requires identical inputs, split manifests, checkpoints/initialization, library versions, and experimental settings; no numerical reproduction is claimed for an incomplete public release.

**EMA configuration in the paper.** The reported main results use the same fixed coefficients, α↑ = 1.0 and α↓ = 0.01, across all five domains and six seeds, without target-specific tuning. Source-only coefficient-selection analysis is separate from the main reported results.

**Smoothing in code.** `src/fusion.py` applies the asymmetric EMA by default. `window=1` gives the unsmoothed score, and `window=32` gives a 32-frame moving-average control.

### Extracting features for new videos

```bash
# folder layout: my_videos/<dataset>/<case>.mp4  (+ optional <case>_mask.mp4 for labels)
python feature_extraction/extract_features.py --in-dir my_videos --out my_features.csv
```

This command describes the intended forensic feature-extraction pipeline. Reproducing the paper-level feature table and validating numerical agreement requires the original videos, matching preprocessing configuration, and reference feature outputs, which are not supplied by this README.

---

## 📁 Repository layout

```
Surveillance-InpaintFusion/
├── src/
│   ├── paths.py  data.py  splits.py  fusion.py  metrics.py
│   ├── branches/        statistical / compression (LightGBM) · CNN-TCN · patch-MIL · temporal-frequency
│   └── core/            model and training implementations used by the branches
├── feature_extraction/  extract_features.py + forensic descriptor code
├── experiments/         one script per table / figure (see above)
├── inference/           run_inference.py (video → per-frame scores)
├── checkpoints/         demo in-domain models (only if released)
├── assets/              figures used in this README
└── data/                ← required external inputs (not tracked by git)
```

---

## 🔓 Code and data availability

The repository is intended to provide the research implementation, configurations, and reproducibility instructions. **Availability of individual code files, checkpoints, split manifests, cached features, and score files must be checked against the actual public repository.** The 603 video variants are **not hosted here**. Access to the underlying surveillance datasets remains subject to the providers' terms, and no separate derived-video download is claimed at present.

Reproducing the reported frame-level AUCs from the fast-path scripts requires the stored branch-score arrays and matching scene-group splits; reproducing them from scratch requires the videos or equivalent pre-extracted features. If these inputs are not published, readers can inspect the method but cannot fully verify the numerical results from this repository alone.

---

## ⚠️ Limitations

- **Generators.** Only two inpainting generators were tested (ProPainter, MiniMax-Remover), and both appear in the source domains. Transfer to unseen generators, repeated transcoding and transmission distortions has not been established.
- **Labels.** Each new domain still needs a few labelled scene groups for adaptation.
- **False alarms.** The fast-rise / slow-decay EMA can prolong transient false alarms.
- **Speed.** It is not a live detector: it needs future frames and full-clip statistics, and feature extraction takes ≈ 97 % of the end-to-end time.

---

## 📝 Citation

**Citation before journal publication.** Cite the available code repository as software, not as a published *Applied Soft Computing* article. Replace `ACCOUNT` with the actual GitHub account before publishing this README. After creating an archived GitHub release in Zenodo, prefer its assigned software DOI. Update the manuscript citation only after its actual publication status is known.

```bibtex
@misc{kim2026surveillanceinpaintfusion,
  author       = {Kim, Songhye and Kim, Hagyeong and Ryu, Jihyeon and Kim, Dan Dongseong and Park, Cheolsoo},
  title        = {Surveillance-InpaintFusion: Source-Referenced Multi-Cue Fusion for Surveillance Video Inpainting Detection},
  year         = {2026},
  howpublished = {GitHub research software repository},
  url          = {https://github.com/ACCOUNT/Surveillance-InpaintFusion},
  note         = {Code repository; publication status not asserted}
}
```

Please also cite the source datasets (LASIESTA, ShanghaiTech, CDnet2014, Street Scene, SBI) and the inpainting methods (ProPainter, MiniMax-Remover).

## 📄 License

- **Code:** MIT (see [`LICENSE`](LICENSE)).
- **Data:** The MIT software license does not cover third-party surveillance footage or its derivatives. Verify distribution permissions from the original datasets before releasing original or generated videos. No public derived-data release is claimed here.
