#!/bin/bash
: "${DATA_ROOT:?Set DATA_ROOT (see generation/README.md, Paths)}"
# 사용법: bash run_propainter_clips.sh {prepared_clips_dir}
PROPAINTER_DIR=${DATA_ROOT}/inpainting_project/ProPainter
CLIPS_DIR=$1

cd "$PROPAINTER_DIR" || exit 1

for frame_dir in "$CLIPS_DIR"/*_forged_frames; do
  [ -d "$frame_dir" ] || continue
  base=$(basename "$frame_dir")
  name="${base%_forged_frames}"
  mask_dir="$CLIPS_DIR/${name}_forged_masks"
  out_dir="$CLIPS_DIR/${name}_propainter_out"

  if [ -f "$out_dir/${name}_forged_frames/inpaint_out.mp4" ]; then
    echo "[SKIP-EXIST] $name"
    continue
  fi

  frame_count=$(find -L "$frame_dir" -maxdepth 1 -type f 2>/dev/null | wc -l)
  mask_count=$(find -L "$mask_dir" -maxdepth 1 -type f 2>/dev/null | wc -l)

  echo "=============================="
  echo "Running ProPainter for $name"
  echo "frames: $frame_count / masks: $mask_count"
  echo "=============================="

  if [ ! -d "$frame_dir" ] || [ "$frame_count" -eq 0 ]; then
    echo "[SKIP] empty frame dir: $frame_dir"
    continue
  fi
  if [ ! -d "$mask_dir" ] || [ "$mask_count" -eq 0 ]; then
    echo "[SKIP] empty mask dir: $mask_dir"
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
