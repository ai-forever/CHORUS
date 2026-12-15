#!/usr/bin/env bash
# Static colloquium tests: no GPU or network needed. They check configs, vLLM command building,
# addressing, restart gates and policy logic.
#
#     ./run_tests.sh            # all tests
#     ./run_tests.sh -k hard    # arguments go to pytest as is
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" -m pytest -p no:cacheprovider . "$@"
