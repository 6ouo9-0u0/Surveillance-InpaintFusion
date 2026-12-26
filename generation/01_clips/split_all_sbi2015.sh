#!/bin/bash
: "${DATA_ROOT:?Set DATA_ROOT (see generation/README.md, Paths)}"
BASE=${DATA_ROOT}/datasets/SBI2015/raw/dateset
OUT=${DATA_ROOT}/datasets/SBI2015/prepared_clips

SEQS="Board Candela_m1.10 CAVIAR1 CAVIAR2 CaVignal HallAndMonitor HumanBody2 IBMtest2"

for seq in $SEQS; do
  python split_frames_for_propainter.py --frames "$BASE/$seq" --masks "$BASE/${seq}_masks" --out "$OUT" --name "$seq"
done
