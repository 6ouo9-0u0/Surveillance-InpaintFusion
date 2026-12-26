# Data release: terms of use

The Surveillance-InpaintFusion data release contains **only derived numbers**:
frame-level features, model scores and split manifests. **No video
frames** of the source datasets, and no inpainted video derived from them, are
redistributed; obtain the sources from their providers (see `data/download.md` in the
code repository) under their own terms. The derived numbers were computed from five
public surveillance datasets: use them for **non-commercial research only**, and cite
both this work and the original datasets.

| Domain | Source dataset | Please cite |
|---|---|---|
| LASIESTA | LASIESTA (Universidad Politécnica de Madrid) | Cuevas et al., CVIU 2016 |
| ShanghaiTech | ShanghaiTech Campus | Luo et al., ICCV 2017 |
| CDnet2014 | ChangeDetection.net 2014 | Wang et al., CVPRW 2014 |
| StreetScene | Street Scene (MERL) | Ramachandra & Jones, WACV 2020 |
| SBI | Scene Background Initialization | Maddalena & Petrosino, ICIAP Workshops 2015 |

Inpainted variants were generated with ProPainter (Zhou et al., ICCV 2023) and
MiniMax-Remover (Zi et al., NeurIPS 2025).

The data must not be used to create or distribute manipulated footage intended
to deceive, or for any purpose other than forensic / detection research.
