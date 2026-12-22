#!/usr/bin/env bash
# Run the end-to-end FPS + tegrastats-power benchmark for every built engine.
# Reps are INTERLEAVED (rep loop outermost) so between-run variance isn't confounded
# with thermal drift within a single config. Each invocation appends one row.
#   REPS=5 PRECS="fp32 fp16 int8" OUT=~/bench/results/orin_fps_power_n5.csv bash orin_run_all.sh
set -u
PY=~/bench/venv/bin/python
ENG=~/bench/engines
OUT="${OUT:-$HOME/bench/results/orin_fps_power.csv}"
mkdir -p "$(dirname "$OUT")"
read -ra MODELS <<< "${MODELS:-yolov8s yolo26n yolo26s yolo12s}"
read -ra PRECS  <<< "${PRECS:-fp32 fp16 int8}"
DUR="${DUR:-20}"
REPS="${REPS:-1}"

for r in $(seq 1 "$REPS"); do
  for m in "${MODELS[@]}"; do
    for p in "${PRECS[@]}"; do
      e="$ENG/${m}_${p}.engine"
      [ -f "$e" ] || { echo "[skip] missing engine $e"; continue; }
      echo "=== rep $r/$REPS : $m $p ==="
      "$PY" ~/bench/orin_bench.py --engine "$e" --model "$m" --precision "$p" \
        --rep "$r" --duration "$DUR" --warmup 50 --baseline-sec 8 --out "$OUT" \
        || echo "[FAIL] rep$r $m $p"
    done
  done
done
echo "ALL_BENCH_DONE"
