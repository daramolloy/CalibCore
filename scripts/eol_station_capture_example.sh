#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Example EOL wrapper: save frames to a temp directory, then run calibration.
# Usage: eol_station_capture_example.sh /path/to/CalibCore /path/to/run.yaml /path/to/image/dir
# Replace the middle section with your camera SDK or v4l2 capture pipeline.
# -----------------------------------------------------------------------------
set -euo pipefail

APP="${1:?CalibCore binary}"
CONFIG="${2:?run YAML}"
IMAGE_DIR="${3:?directory of calibration images}"

if [[ ! -x "$APP" ]]; then
  echo "Not executable: $APP" >&2
  exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "Missing config: $CONFIG" >&2
  exit 1
fi
if [[ ! -d "$IMAGE_DIR" ]]; then
  echo "Missing image dir: $IMAGE_DIR" >&2
  exit 1
fi

exec "$APP" --config "$CONFIG" --image "$IMAGE_DIR"
