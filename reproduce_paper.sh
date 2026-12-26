#!/usr/bin/env bash
# Recomputes every LODO number of the proposed method from the stored
# predictions of the data archive (CPU only, roughly 20 min).
# Outputs: results/*.json and results/logs/*.md
#   CIF_DATA_ROOT=/path/to/Surveillance-InpaintFusion-data/data bash reproduce_paper.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/logs
run() { local name=$1; shift; echo "== $name $*"; python "experiments/$name.py" "$@" | tee "results/logs/${name}${1:+_${1#--}}.md"; }

python tools/check_split_overlap.py | tee results/logs/split_overlap_check.md   # zero scene-group overlap, from the manifests alone
run export_split_manifests --check     # Table 3 + manifests match the split code
run paper_tables_lodo                  # Tables 5, 7, 9, Fig. 11, Table S1
run normalizer_comparison_lodo         # Table 10: Source-CDF vs min-max / z-score / robust-z / tanh / raw
run within_video_auc                   # per-video (temporal localisation) AUC
run within_video_auc --no-ema
run ema_source_only_selection          # EMA (rise, decay) chosen without target labels
echo "done: results/"
