#!/usr/bin/env bash
# Launch the PySide6 GUI on Linux/macOS (development).
# From repo root, after: cmake --build --preset default  and  uv pip install -e ".[gui]"
#
# Usage:
#   ./scripts/run_calibcore_gui.sh
# Optional override:
#   CALIBCORE_EXE=/path/to/CalibCore ./scripts/run_calibcore_gui.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BIN_DEFAULT="$ROOT/build/default/CalibCore"
BIN_RELEASE="$ROOT/build/release/CalibCore"

if [[ -z "${CALIBCORE_EXE:-}" ]]; then
  if [[ -x "$BIN_DEFAULT" ]]; then
    export CALIBCORE_EXE="$BIN_DEFAULT"
  elif [[ -x "$BIN_RELEASE" ]]; then
    export CALIBCORE_EXE="$BIN_RELEASE"
  fi
fi

if command -v uv >/dev/null 2>&1; then
  if [[ -f "$ROOT/local_libs/usr/lib/x86_64-linux-gnu/libxkbfile.so.1" ]]; then
    export LD_LIBRARY_PATH="$ROOT/local_libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
  fi
  exec uv run calibcore-gui "$@"
fi

if [[ -n "${VIRTUAL_ENV:-}" ]] && command -v calibcore-gui >/dev/null 2>&1; then
  if [[ -f "$ROOT/local_libs/usr/lib/x86_64-linux-gnu/libxkbfile.so.1" ]]; then
    export LD_LIBRARY_PATH="$ROOT/local_libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
  fi
  exec calibcore-gui "$@"
fi

echo "Install the gui extra and use uv, or activate a venv with calibcore-gui on PATH:" >&2
echo "  uv pip install -e \".[gui]\"" >&2
echo "  uv run calibcore-gui" >&2
exit 1

