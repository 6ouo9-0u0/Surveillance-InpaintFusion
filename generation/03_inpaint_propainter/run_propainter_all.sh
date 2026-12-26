#!/bin/bash

PROPAINTER_DIR=~/inpainting_project/ProPainter
DATA_DIR=~/datasets/LASIESTA
CSV_FILE="$DATA_DIR/forge_ranges.csv"

cd "$PROPAINTER_DIR" || exit 1

tail -n +2 "$CSV_FILE" | while IFS=, read -r seq start end; do
  frame_dir="$DATA_DIR/${seq}_forged_frames"
  mask_dir="$DATA_DIR/${seq}_forged_masks"
  out_dir="$DATA_DIR/${seq}_propainter_out"

  frame_count=$(find "$frame_dir" -maxdepth 1 -type f 2>/dev/null | wc -l)
  mask_count=$(find "$mask_dir" -maxdepth 1 -type f 2>/dev/null | wc -l)

  echo "=============================="
  echo "Running ProPainter for $seq"
  echo "frames: $frame_count / masks: $mask_count"
  echo "=============================="

  if [ ! -d "$frame_dir" ] || [ "$frame_count" -eq 0 ]; then
    echo "[SKIP] empty or missing frame dir: $frame_dir"
    continue
  fi

  if [ ! -d "$mask_dir" ] || [ "$mask_count" -eq 0 ]; then
    echo "[SKIP] empty or missing mask dir: $mask_dir"
    continue
  fi

  python inference_propainter.py \
    --video "$frame_dir" \
    --mask "$mask_dir" \
    --output "$out_dir" \
    --height 240 \
    --width 320 \
    --subvideo_length 50 \
    --fp16
done
