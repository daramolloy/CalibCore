#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# CalibCore integration tests (config YAML, compare-all + --debug artifacts, invalid argv).
# Usage: cli_integration_tests.sh <CalibCore> [generate_cli_checkerboard_fixtures]
# Requires: synthetic images from the C++ fixture generator (preferred) or Python+OpenCV.
# All runs use cwd=$TMP so fixed paths land under $TMP/outputs/.
# -----------------------------------------------------------------------------
set -euo pipefail

CLI_BIN="${1:?Usage: cli_integration_tests.sh /path/to/CalibCore [path/to/generate_cli_checkerboard_fixtures]}"
GEN_BIN="${2:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GEN_PY="${ROOT}/tests/generate_checkerboard_fixtures.py"

run_python() {
  (cd "$ROOT" && "$@")
}
PYTHON=(python3)
if ! command -v python3 >/dev/null 2>&1; then
  echo "cli_integration_tests: install python3 or pass generate_checkerboard_fixtures binary as arg2" >&2
  exit 1
fi
if ! python3 -c "import cv2" >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1 && (cd "$ROOT" && uv run python3 -c "import cv2") >/dev/null 2>&1; then
    PYTHON=(uv run python3)
  else
    echo "cli_integration_tests: pass generate_checkerboard_fixtures binary as arg2, or install python3-opencv" >&2
    exit 1
  fi
fi

TMP="$(mktemp -d)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

cd "$TMP"

IMG_DIR="${TMP}/images"
OUT_DIR="${TMP}/outputs"
OUT_JSON="${OUT_DIR}/calibration_result.json"
OUT_EEPROM="${OUT_DIR}/calibration_eeprom.bin"
OUT_COMP="${OUT_DIR}/calibration_model_comparison.json"
CONFIG_YAML="${TMP}/experiment.yaml"

if [[ -n "$GEN_BIN" ]]; then
  "$GEN_BIN" "$IMG_DIR" 12 9 6
else
  run_python "${PYTHON[@]}" "$GEN_PY" "$IMG_DIR" --count 12 --cols 9 --rows 6
fi

fail() {
  echo "cli_integration_tests FAILED: $*" >&2
  exit 1
}

assert_file_nonempty() {
  [[ -s "$1" ]] || fail "missing or empty file: $1"
}

assert_not_exists() {
  [[ ! -e "$1" ]] || fail "expected absent but exists: $1"
}

stderr_match() {
  local pattern="$1"
  shift
  local err
  err="$("$@" 2>&1)" || true
  if ! grep -qE "$pattern" <<<"$err"; then
    echo "Expected stderr to match /$pattern/, got:" >&2
    echo "$err" >&2
    fail "stderr pattern mismatch"
  fi
}

# --- Config file run (paths.image_input: directory; --image is the folder) ---
cat >"$CONFIG_YAML" <<EOF
%YAML:1.0
mode: single
paths:
  image_input: directory
target: checkerboard
camera_model: pinhole
solver: ceres
eeprom_layout: basic_v1
rows: 6
cols: 9
max_iterations: 3
EOF

rm -rf "$OUT_DIR"
"$CLI_BIN" --config "$CONFIG_YAML" --image "$IMG_DIR" || true
assert_file_nonempty "$OUT_JSON"
assert_file_nonempty "$OUT_EEPROM"

# --- Compare-all without --debug: JSON+EEPROM only (no comparison JSON, no viz extras) ---
cat >"$CONFIG_YAML" <<EOF
%YAML:1.0
mode: compare-all
paths:
  image_input: directory
target: checkerboard
camera_model: pinhole
solver: ceres
eeprom_layout: basic_v1
rows: 6
cols: 9
max_iterations: 2
EOF

rm -rf "$OUT_DIR"
"$CLI_BIN" --config "$CONFIG_YAML" --image "$IMG_DIR" || true

assert_file_nonempty "$OUT_JSON"
assert_file_nonempty "$OUT_EEPROM"
assert_not_exists "$OUT_COMP"
assert_not_exists "${OUT_DIR}/viz/compare_all_radius_vs_field_angle.csv"

# --- Compare-all with --debug: comparison JSON + compare-all viz ---
cat >"$CONFIG_YAML" <<EOF
%YAML:1.0
mode: compare-all
paths:
  image_input: directory
target: checkerboard
camera_model: pinhole
solver: ceres
eeprom_layout: basic_v1
rows: 6
cols: 9
max_iterations: 2
debug: 1
EOF

rm -rf "$OUT_DIR"
"$CLI_BIN" --config "$CONFIG_YAML" --image "$IMG_DIR" || true

assert_file_nonempty "$OUT_COMP"
assert_file_nonempty "${OUT_DIR}/viz/compare_all_radius_vs_field_angle.csv"
assert_file_nonempty "${OUT_DIR}/viz/compare_all_radius_vs_field_angle.png"
assert_file_nonempty "${OUT_DIR}/viz/compare_all_angular_resolution_vs_field_angle.csv"
assert_file_nonempty "${OUT_DIR}/viz/compare_all_angular_resolution_vs_field_angle.png"

# --- Default run: no summaries, viz, or profile without pipeline.debug ---
cat >"$CONFIG_YAML" <<EOF
%YAML:1.0
mode: single
paths:
  image_input: directory
target: checkerboard
camera_model: pinhole
solver: ceres
eeprom_layout: basic_v1
rows: 6
cols: 9
max_iterations: 2
EOF

rm -rf "$OUT_DIR"
"$CLI_BIN" --config "$CONFIG_YAML" --image "$IMG_DIR" || true

assert_file_nonempty "$OUT_JSON"
assert_file_nonempty "$OUT_EEPROM"
assert_not_exists "${OUT_DIR}/calibration_summary.md"
assert_not_exists "${OUT_DIR}/calibration_summary.html"
assert_not_exists "${OUT_DIR}/runtime_profile.json"
if [[ -f "${OUT_DIR}/viz/report.txt" ]]; then
  fail "did not expect viz report.txt without pipeline.debug"
fi

# --- pipeline.debug enables summaries, viz, and runtime profile JSON ---
cat >"$CONFIG_YAML" <<EOF
%YAML:1.0
mode: single
paths:
  image_input: directory
target: checkerboard
camera_model: pinhole
solver: ceres
eeprom_layout: basic_v1
rows: 6
cols: 9
max_iterations: 2
debug: 1
EOF

rm -rf "$OUT_DIR"
"$CLI_BIN" --config "$CONFIG_YAML" --image "$IMG_DIR" || true

assert_file_nonempty "${OUT_DIR}/calibration_summary.md"
assert_file_nonempty "${OUT_DIR}/calibration_summary.html"
assert_file_nonempty "${OUT_DIR}/runtime_profile.json"
assert_file_nonempty "${OUT_DIR}/viz/report.txt"

# --- Invalid options: helpful messages ---
stderr_match "Unknown argument" "$CLI_BIN" --config "$CONFIG_YAML" --image "$IMG_DIR" --not-a-flag || true

cat >"${TMP}/bad_target.yaml" <<EOF
%YAML:1.0
paths:
  image_input: directory
target: definitely_not_a_target
camera_model: pinhole
EOF
stderr_match "Invalid target" "$CLI_BIN" --config "${TMP}/bad_target.yaml" --image "$IMG_DIR" || true

cat >"${TMP}/bad_model.yaml" <<EOF
%YAML:1.0
paths:
  image_input: directory
target: checkerboard
camera_model: not_a_model
EOF
stderr_match "Invalid camera model" "$CLI_BIN" --config "${TMP}/bad_model.yaml" --image "$IMG_DIR" || true

cat >"${TMP}/bad_mode.yaml" <<EOF
%YAML:1.0
mode: typo-mode
paths:
  image_input: directory
target: checkerboard
camera_model: pinhole
EOF
stderr_match "single, compare-all" "$CLI_BIN" --config "${TMP}/bad_mode.yaml" --image "$IMG_DIR" || true

echo "cli_integration_tests: OK"
