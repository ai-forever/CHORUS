#!/usr/bin/env bash
# colloquium 的静态测试：不需要 GPU 和网络。检查配置、vLLM 命令构建、
# 寻址、重启 gate 和策略逻辑。
#
#     ./run_tests.sh            # 全部测试
#     ./run_tests.sh -k hard    # 参数原样传给 pytest
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" -m pytest -p no:cacheprovider . "$@"
