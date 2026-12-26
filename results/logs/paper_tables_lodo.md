predictions: ../Surveillance-InpaintFusion-data/data/predictions/da_onoff_35d
  lasiesta done
  shanghaitech done
  cdnet done
  streetscene done
  sbi done

### Table 7 - LODO with and without branch-specific target adaptation

| Held-out domain | Without DA | Proposed (EMA + DA) | Δ AUC (improved seeds) |
|---|---|---|---|
| LASIESTA | 0.6517 ± 0.0238 | 0.7912 ± 0.0319 | +0.1394 (6/6) |
| ShanghaiTech | 0.7054 ± 0.0304 | 0.8372 ± 0.0516 | +0.1319 (6/6) |
| CDnet2014 | 0.6401 ± 0.0250 | 0.7706 ± 0.0243 | +0.1305 (6/6) |
| StreetScene | 0.7696 ± 0.0191 | 0.8756 ± 0.0494 | +0.1060 (5/6) |
| SBI | 0.7921 ± 0.0151 | 0.8597 ± 0.0353 | +0.0676 (6/6) |
| Macro AUC | 0.7118 ± 0.0081 | 0.8269 ± 0.0094 | +0.1151 (6/6) |
| Seed-wise minimum | 0.6276 ± 0.0123 | 0.7560 ± 0.0173 | +0.1284 |

### Table 5 - Proposed (EMA + DA) macro AUC per seed

| Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---|---|---|---|
| 0.8264 | 0.8309 | 0.8087 | 0.8296 | 0.8358 | 0.8297 |

### Table 9 - Score-processing ablations (macro AUC)

| Configuration | Without DA | Δ | With DA | Δ |
|---|---|---|---|---|
| Proposed | 0.7118 ± 0.0081 | – | 0.8269 ± 0.0094 | – |
| Without temporal smoothing | 0.6854 ± 0.0089 | -0.0264 (6/6) | 0.7901 ± 0.0120 | -0.0368 (6/6) |
| Without Source-CDF calibration | 0.6776 ± 0.0063 | -0.0342 (6/6) | 0.6736 ± 0.0230 | -0.1532 (6/6) |

### Fig. 11 - Single branch vs. five-branch fusion (macro / seed-wise worst AUC)

| Branch | ZS macro | ZS worst | DA macro | DA worst | fusion better (DA seeds, paired p) |
|---|---|---|---|---|---|
| Statistical (LightGBM, 47-D) | 0.6782 ± 0.0065 | 0.6359 ± 0.0111 | 0.6074 ± 0.0350 | 0.5045 ± 0.0416 | 6/6, p=1.5e-05 |
| Compression (LightGBM, 36-D) | 0.5977 ± 0.0065 | 0.5520 ± 0.0118 | 0.6387 ± 0.0109 | 0.5207 ± 0.0535 | 6/6, p=1.1e-06 |
| Residual (CNN-TCN) | 0.6749 ± 0.0382 | 0.5676 ± 0.0408 | 0.7782 ± 0.0205 | 0.7033 ± 0.0203 | 6/6, p=9.0e-04 |
| Local patch (MIL) | 0.6043 ± 0.0244 | 0.5166 ± 0.0119 | 0.7212 ± 0.0240 | 0.6371 ± 0.0226 | 6/6, p=4.2e-05 |
| Temporal-frequency (35-D) | 0.7012 ± 0.0133 | 0.6230 ± 0.0156 | 0.7549 ± 0.0209 | 0.7015 ± 0.0608 | 6/6, p=1.2e-03 |
| **Five-branch fusion** | 0.7118 ± 0.0081 | 0.6276 ± 0.0123 | 0.8269 ± 0.0094 | 0.7560 ± 0.0173 | – |

DA On vs Off paired t-test over seeds: p = 2.91e-06
wrote <repo>/results/paper_tables_lodo.json (Table S1 arrays: key 'on|full' / 'off|full')
