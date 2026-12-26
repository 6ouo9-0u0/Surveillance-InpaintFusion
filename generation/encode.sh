#!/usr/bin/env bash
# Codec control applied to EVERY video of the benchmark (pristine, ProPainter,
# MiniMax-Remover and masks alike), so that no class differs from another by its
# encoder settings: H.264 (libx264), CRF 23, 24 fps, GOP 24, yuv420p.
# Usage: bash generation/encode.sh <input video> <output.mp4>
set -euo pipefail
ffmpeg -y -i "$1" -r 24 -g 24 -c:v libx264 -crf 23 -pix_fmt yuv420p "$2"
