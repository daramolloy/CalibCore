#!/usr/bin/env bash
# Remove repo-root calibration outputs and outputs/ (generated runs, not source).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

rm -rf outputs
rm -f calibration_*.bin calibration_*.json calibration_*.png calibration_*.csv

echo "Cleaned generated calibration artifacts."
