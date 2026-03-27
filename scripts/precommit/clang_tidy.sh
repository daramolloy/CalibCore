#!/usr/bin/env bash
# Pre-commit: clang-tidy using build/default/compile_commands.json (skips if missing).
set -euo pipefail

if ! command -v clang-tidy >/dev/null 2>&1; then
  echo "clang-tidy is required for this hook. Install it (e.g. sudo apt install clang-tidy)." >&2
  exit 1
fi

if [ "$#" -eq 0 ]; then
  exit 0
fi

if [ ! -f "build/default/compile_commands.json" ]; then
  echo "Skipping clang-tidy hook: build/default/compile_commands.json not found." >&2
  echo "Run: cmake --preset default" >&2
  exit 0
fi

clang-tidy -p build/default "$@"
