#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-colloquium}" in
  colloquium|fusion)
    : "${OPENROUTER_API_KEY:?Export OPENROUTER_API_KEY for the remote Colloquium configuration}"
    exec python -m colloquium.serve --config colloquium/configs/remote/hard_economy_optimized.yaml --port "${COLLOQUIUM_PORT:-${FUSION_PORT:-8000}}"
    ;;
  router|router-vllm)
    exec bash router/vllm/serve_vllm.sh
    ;;
  router-hf)
    exec docker compose -f router/hf/docker-compose.yml up -d --build
    ;;
  *)
    echo "Usage: $0 {colloquium|router|router-hf}" >&2
    exit 2
    ;;
esac
