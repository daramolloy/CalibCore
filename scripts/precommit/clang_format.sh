#!/usr/bin/env bash
# Pre-commit wrapper: in-place clang-format on staged C/C++ sources.
set -euo pipefail

if ! command -v clang-format >/dev/null 2>&1; then
  echo "clang-format is required for pre-commit. Install it (e.g. sudo apt install clang-format)." >&2
  exit 1
fi

if [ "$#" -eq 0 ]; then
  exit 0
fi

clang-format -i "$@"
