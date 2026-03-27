"""
Optional integration check: synthetic pack vs ``camera_gt.json`` for camera 0.

Requires a built ``CalibCore`` and generated images under
``tests/test_images/synthetic/calibration_images/camera_000/``.

Run::
    pytest tests/test_synthetic_gt_recovery.py -v
"""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_CALIB_APP = _ROOT / "build/default/CalibCore"
_SCRIPT = _ROOT / "scripts/synthetic_gt_recovery_eval.py"
_CAM0_CHECKER = (
    _ROOT
    / "tests/test_images/synthetic/calibration_images/camera_000/checkerboard/images"
)
_CAM0_GT = (
    _ROOT / "tests/test_images/synthetic/calibration_images/camera_000/camera_gt.json"
)


@pytest.mark.skipif(
    not _CALIB_APP.is_file(),
    reason="CalibCore not built (build/default/CalibCore)",
)
@pytest.mark.skipif(
    not _CAM0_CHECKER.is_dir() or not list(_CAM0_CHECKER.glob("*.png")),
    reason="synthetic checkerboard images missing (run generate_calibration_images_from_gt_csv.py)",
)
@pytest.mark.skipif(not _CAM0_GT.is_file(), reason="camera_gt.json missing")
def test_camera_zero_checkerboard_radial_poly_recovers() -> None:
    """Smoke: one model, one target — ``radial_poly_cam`` should converge on GT-synthetic data."""
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        out_csv = Path(tmp.name)
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(_SCRIPT),
                "--calib-app",
                str(_CALIB_APP),
                "--camera-indices",
                "0",
                "--targets",
                "checkerboard",
                "--models",
                "radial_poly_cam",
                "--output-csv",
                str(out_csv),
                "--quiet",
            ],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        with out_csv.open(newline="", encoding="utf-8") as f:
            row = next(csv.DictReader(f))
        assert row.get("model") == "radial_poly_cam"
        assert row.get("converged") in ("True", "true", "1")
    finally:
        out_csv.unlink(missing_ok=True)
