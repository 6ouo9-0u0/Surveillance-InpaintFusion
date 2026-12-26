#!/bin/bash

ROOT=~/datasets/LASIESTA/final_dataset

for seq_dir in "$ROOT"/*; do
  [ -d "$seq_dir" ] || continue

  frames_dir="$seq_dir/original_frames"
  out_mp4="$seq_dir/original.mp4"

  if [ ! -d "$frames_dir" ]; then
    echo "[SKIP] no original_frames: $seq_dir"
    continue
  fi

  frame_count=$(find "$frames_dir" -maxdepth 1 -name "*.png" | wc -l)
  if [ "$frame_count" -eq 0 ]; then
    echo "[SKIP] empty original_frames: $seq_dir"
    continue
  fi

  echo "[MAKE] $out_mp4 ($frame_count frames)"

  ffmpeg -y -framerate 30 \
    -i "$frames_dir/%05d.png" \
    -c:v libx264 -pix_fmt yuv420p \
    "$out_mp4"
done
