#!/usr/bin/env bash
set -Eeuo pipefail

fail() {
  printf 'GH200 experiment guard: %s\n' "$1" >&2
  exit 2
}

[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_PARTITION:-}" ]] \
  || fail "requires an existing GH200 Slurm allocation"
[[ "$SLURM_JOB_PARTITION" == "gpu-grace-h200-141g" ]] \
  || fail "allocation is not on gpu-grace-h200-141g"
[[ "$#" -gt 0 ]] || fail "requires a command to execute"

gpu_count="${SLURM_GPUS_ON_NODE:-}"
[[ "$gpu_count" =~ ^[1-9][0-9]*$ ]] || fail "allocation does not report visible GPUs"
visible_count=0
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  visible_count=$(awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")
fi
(( visible_count >= gpu_count )) || fail "CUDA_VISIBLE_DEVICES does not match the allocation"

gpu_names="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)" \
  || fail "cannot verify allocated accelerator type"
[[ -n "$gpu_names" ]] || fail "no visible accelerator was reported"
gpu_name_count=$(grep -c . <<<"$gpu_names")
(( gpu_name_count >= gpu_count )) || fail "fewer accelerators are visible than allocated"
while IFS= read -r gpu_name; do
  [[ "$gpu_name" == *GH200* ]] || fail "visible accelerator is not a GH200: $gpu_name"
done <<<"$gpu_names"

exec "$@"
