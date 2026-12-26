#!/bin/bash
: "${DATA_ROOT:?Set DATA_ROOT (see generation/README.md, Paths)}"
echo "=== CDnet2014 클립 시작 $(date) ==="
bash run_propainter_clips.sh ${DATA_ROOT}/datasets/CDnet2014/prepared_clips
echo "=== CDnet2014 클립 완료 $(date) ==="

echo "=== LASIESTA 클립 시작 $(date) ==="
bash run_propainter_clips.sh ${DATA_ROOT}/datasets/LASIESTA/prepared_clips
echo "=== LASIESTA 클립 완료 $(date) ==="

echo "=== SBI2015 클립 시작 $(date) ==="
bash run_propainter_clips.sh ${DATA_ROOT}/datasets/SBI2015/prepared_clips
echo "=== SBI2015 클립 완료 $(date) ==="

echo "=== 전체 완료 $(date) ==="
