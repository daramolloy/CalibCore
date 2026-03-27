"""Guardrail: stable top-level keys in outputs/calibration_result.json shape."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "calibration_report_minimal.json"

# Keys always emitted by AppShared::toJsonCalibrationReport (non-optional sections).
_REQUIRED_TOP_LEVEL = [
    "application",
    "wallClock",
    "input",
    "detection",
    "converged",
    "solverSummary",
    "solverOptions",
    "quality",
    "intrinsicModelId",
    "principalPointOffsetFromCenterPx",
    "intrinsics",
    "forwardDistortion",
    "backwardUndistortion",
    "frameDiagnostics",
    "stageTimingsMs",
    "outputs",
]


class TestCalibrationReportJsonShape(unittest.TestCase):
    def test_fixture_has_required_keys(self) -> None:
        data = json.loads(_FIXTURE.read_text(encoding="utf-8"))
        for key in _REQUIRED_TOP_LEVEL:
            self.assertIn(key, data, msg=f"missing top-level key: {key!r}")


if __name__ == "__main__":
    unittest.main()
