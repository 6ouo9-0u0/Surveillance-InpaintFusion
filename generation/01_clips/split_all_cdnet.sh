#!/bin/bash
: "${DATA_ROOT:?Set DATA_ROOT (see generation/README.md, Paths)}"
CDNET_DIR=${DATA_ROOT}/datasets/CDnet2014/prepared_test
OUT=${DATA_ROOT}/datasets/CDnet2014/prepared_clips

for frame_dir in "$CDNET_DIR"/*_forged_frames; do
  [ -d "$frame_dir" ] || continue
  base=$(basename "$frame_dir")
  name="${base%_forged_frames}"
  mask_dir="$CDNET_DIR/${name}_forged_masks"
  [ -d "$mask_dir" ] || { echo "[SKIP] $name: 마스크 없음"; continue; }
  python split_frames_for_propainter.py --frames "$frame_dir" --masks "$mask_dir" --out "$OUT" --name "$name"
done
