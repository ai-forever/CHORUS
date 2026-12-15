#!/usr/bin/env bash
# Статические тесты colloquium: GPU и сеть не нужны — проверяются конфиги, сборка команд vLLM,
# адресация, гейты перезапуска и логика политик.
#
#     ./run_tests.sh            # все тесты
#     ./run_tests.sh -k hard    # аргументы уходят в pytest как есть
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" -m pytest -p no:cacheprovider . "$@"
