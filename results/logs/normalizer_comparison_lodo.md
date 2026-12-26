  lasiesta done
  shanghaitech done
  cdnet done
  streetscene done
  sbi done

== DA, with asymmetric EMA (final pipeline)
  raw       macro 0.6736 ± 0.0230  worst 0.5762 ± 0.0550 | CDF - it +0.1532 (6/6, p=7.4e-06)
  minmax    macro 0.7842 ± 0.0227  worst 0.6725 ± 0.0679 | CDF - it +0.0427 (6/6, p=4.2e-03)
  zscore    macro 0.7561 ± 0.0228  worst 0.6385 ± 0.0692 | CDF - it +0.0707 (6/6, p=4.5e-04)
  robust_z  macro 0.7641 ± 0.0162  worst 0.6328 ± 0.0683 | CDF - it +0.0627 (6/6, p=1.9e-04)
  tanh      macro 0.7567 ± 0.0223  worst 0.6393 ± 0.0691 | CDF - it +0.0702 (6/6, p=4.2e-04)
  cdf       macro 0.8269 ± 0.0094  worst 0.7560 ± 0.0173

== ZS, with asymmetric EMA (final pipeline)
  raw       macro 0.6776 ± 0.0063  worst 0.6360 ± 0.0154 | CDF - it +0.0342 (6/6, p=1.2e-04)
  minmax    macro 0.7061 ± 0.0163  worst 0.6075 ± 0.0162 | CDF - it +0.0057 (5/6, p=2.0e-01)
  zscore    macro 0.7114 ± 0.0107  worst 0.6256 ± 0.0103 | CDF - it +0.0004 (4/6, p=8.2e-01)
  robust_z  macro 0.7115 ± 0.0166  worst 0.6167 ± 0.0121 | CDF - it +0.0003 (3/6, p=9.5e-01)
  tanh      macro 0.7113 ± 0.0107  worst 0.6256 ± 0.0103 | CDF - it +0.0004 (4/6, p=8.2e-01)
  cdf       macro 0.7118 ± 0.0081  worst 0.6276 ± 0.0123

== DA, no smoothing
  raw       macro 0.6484 ± 0.0213  worst 0.5159 ± 0.0603 | CDF - it +0.1417 (6/6, p=2.4e-05)
  minmax    macro 0.7509 ± 0.0293  worst 0.6122 ± 0.0791 | CDF - it +0.0392 (6/6, p=1.9e-02)
  zscore    macro 0.7239 ± 0.0270  worst 0.5716 ± 0.0734 | CDF - it +0.0662 (6/6, p=1.9e-03)
  robust_z  macro 0.7350 ± 0.0172  worst 0.5646 ± 0.0723 | CDF - it +0.0551 (6/6, p=6.5e-04)
  tanh      macro 0.7242 ± 0.0268  worst 0.5722 ± 0.0735 | CDF - it +0.0659 (6/6, p=1.9e-03)
  cdf       macro 0.7901 ± 0.0120  worst 0.7122 ± 0.0258

== ZS, no smoothing
  raw       macro 0.6620 ± 0.0049  worst 0.6204 ± 0.0077 | CDF - it +0.0233 (6/6, p=3.6e-03)
  minmax    macro 0.6759 ± 0.0177  worst 0.6047 ± 0.0196 | CDF - it +0.0095 (5/6, p=5.8e-02)
  zscore    macro 0.6800 ± 0.0105  worst 0.6199 ± 0.0119 | CDF - it +0.0053 (6/6, p=3.5e-02)
  robust_z  macro 0.6833 ± 0.0163  worst 0.6164 ± 0.0058 | CDF - it +0.0021 (3/6, p=6.6e-01)
  tanh      macro 0.6800 ± 0.0105  worst 0.6199 ± 0.0119 | CDF - it +0.0053 (6/6, p=3.5e-02)
  cdf       macro 0.6854 ± 0.0089  worst 0.6250 ± 0.0114
