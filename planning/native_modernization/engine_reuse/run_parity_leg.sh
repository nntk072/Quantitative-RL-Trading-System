#!/usr/bin/env bash
# ENGINE-REUSE item 4 (nautilus parity): minimal vs nautilus_trader 2.0.0rc6 on every spike scenario.
# Run inside one Slurm CPU allocation from the worktree root.
set -euo pipefail
PY="${PY:-/scratch/work/nguyenl37/Quantitative-RL-Trading-System/.venv-x86/bin/python}"
OUT="planning/native_modernization/engine_reuse/results/parity"
mkdir -p "$OUT"
SCENARIOS=$("$PY" -c "import pathlib, planning.native_modernization.engine_reuse.spike as s; print(' '.join(s.scenarios(pathlib.Path('.')).keys()))")
for s in $SCENARIOS; do
  "$PY" -m planning.native_modernization.engine_reuse.spike run --engine minimal --scenario "$s" --root . --out "$OUT/minimal_$s.json"
  "$PY" -m planning.native_modernization.engine_reuse.spike run --engine nautilus --scenario "$s" --root . --out "$OUT/nautilus_$s.json"
  "$PY" -m planning.native_modernization.engine_reuse.spike compare --left "$OUT/minimal_$s.json" --right "$OUT/nautilus_$s.json" --out "$OUT/cmp_$s.json"
done
"$PY" -c "
import json,glob
rows=[json.load(open(f)) for f in sorted(glob.glob('$OUT/cmp_*.json'))]
print(json.dumps({'scenarios':len(rows),'steps_compared':sum(r['steps_compared'] for r in rows),'steps_identical':sum(r['steps_identical'] for r in rows)}))
"
