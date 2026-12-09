#!/usr/bin/env bash
# ENGINE-REUSE item 1 benchmark leg: minimal, minimal batch sizes 1-32, and the existing backend, 10 repeats each.
# Run inside one Slurm CPU allocation: srun ... bash planning/native_modernization/engine_reuse/run_benchmark_leg.sh
set -euo pipefail
PY="${PY:-/scratch/work/nguyenl37/Quantitative-RL-Trading-System/.venv-x86/bin/python}"
OUT="planning/native_modernization/engine_reuse/results"
for engine in minimal minimal_batch existing; do
  "$PY" -m planning.native_modernization.engine_reuse.timing --engine "$engine" --reps 10 --root . --out "$OUT/bench_${engine}.json"
done
