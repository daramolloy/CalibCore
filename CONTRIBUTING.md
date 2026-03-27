# Contributing to CalibCore

## Development setup

1. Install system dependencies (see [README.md](README.md#getting-started)).
2. Configure and build:

   ```bash
   cmake --preset default --fresh
   cmake --build --preset default --parallel
   ```

3. Run tests:

   ```bash
   ctest --preset default --output-on-failure
   ```

   `tests/app_integration_tests.sh` needs Python **OpenCV** (`import cv2`). On Ubuntu: `sudo apt install python3-opencv`. Optional second argument: path to a `generate_checkerboard_fixtures` helper binary if you use that instead of the Python generator.

   ```bash
   bash tests/app_integration_tests.sh build/default/CalibCore
   ```

4. Install [pre-commit](https://pre-commit.com/) and run hooks locally (C++ format/tidy, Python ruff):

   ```bash
   pip install pre-commit
   pre-commit install
   cmake --preset default   # compile_commands.json for clang-tidy
   pre-commit run --all-files
   ```

5. Python unit tests (JSON shape guardrail):

   ```bash
   python3 -m unittest discover -s tests/unit -p 'test_*.py' -v
   ```

## Pull requests

- Keep changes focused and consistent with existing style (see hooks above).
- Update [CHANGELOG.md](CHANGELOG.md) for user-visible behavior or API changes.
- If you change the calibration JSON report schema, update `tests/fixtures/calibration_report_minimal.json` and `tests/unit/test_calibration_report_json_shape.py`.

## License

By contributing, you agree that your contributions are licensed under the same terms as the project (see [LICENSE](LICENSE)).
