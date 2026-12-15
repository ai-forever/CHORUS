#!/usr/bin/env bash
# Serve the Clef-Flash joint head on vLLM's /v1/systemone endpoint.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
model="${MODEL:-${ROUTER_CHECKPOINT:-$root/checkpoints/chorus-router}}"
for file in decision_model.json joint_head_config.json joint_head.safetensors; do
    if [[ ! -f "$model/$file" ]]; then
        printf 'Missing %s/%s. Download the router checkpoint or set ROUTER_CHECKPOINT.\n' "$model" "$file" >&2
        exit 1
    fi
done

export CUDA_VISIBLE_DEVICES="${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
if [[ -n "${VLLM_PY:-}" && -z "${VLLM_BIN:-}" ]]; then
    command=("$VLLM_PY" -m vllm.entrypoints.cli.main)
else
    command=("${VLLM_BIN:-vllm}")
fi

exec "${command[@]}" serve "$model" \
    --served-model-name "${SERVED_MODEL_NAME:-chorus-router}" \
    --host "${HOST:-0.0.0.0}" --port "${PORT:-${ROUTER_PORT:-8001}}" \
    --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-16384}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" "$@"
