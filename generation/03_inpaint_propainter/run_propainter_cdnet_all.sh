#!/bin/bash
: "${DATA_ROOT:?Set DATA_ROOT (see generation/README.md, Paths)}"
PROPAINTER_DIR=${DATA_ROOT}/inpainting_project/ProPainter
CDNET_DIR=${DATA_ROOT}/datasets/CDnet2014
PREPARED_DIR="$CDNET_DIR/prepared_test"
CSV_FILE="$CDNET_DIR/cdnet_forge_ranges.csv"

cd "$PROPAINTER_DIR" || exit 1

tail -n +2 "$CSV_FILE" | while IFS=, read -r category seq start end; do
  base="${category}_${seq}"

  # suffix 결정: 같은 seq가 여러 줄이면 _s{start}_e{end} 붙음
  count=$(grep -c "^${category},${seq}," "$CSV_FILE")
  if [ "$count" -gt 1 ]; then
    name="${base}_s${start}_e${end}"
  else
    name="${base}"
  fi

  frame_dir="$PREPARED_DIR/${name}_forged_frames"
  mask_dir="$PREPARED_DIR/${name}_forged_masks"
  out_dir="$PREPARED_DIR/${name}_propainter_out"

  frame_count=$(find "$frame_dir" -maxdepth 1 -type f 2>/dev/null | wc -l)
  mask_count=$(find "$mask_dir" -maxdepth 1 -type f 2>/dev/null | wc -l)

  echo "=============================="
  echo "Running ProPainter for $name"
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
