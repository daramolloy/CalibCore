# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-03-27

### Changed

- Project and packaging are branded **CalibCore** (executable `CalibCore`, CMake project `CalibCore`, Python package `calibcore_gui`, env `CALIBCORE_EXE`, console script `calibcore-gui`). Previous names referring to “Ultimate Camera Calibration” / `ucc` are removed.

### Added

- Getting started documentation in the README, `CONTRIBUTING.md`, and this changelog.
- Python guardrail test for stable top-level keys in `calibration_result.json` (`tests/unit/test_calibration_report_json_shape.py`).
