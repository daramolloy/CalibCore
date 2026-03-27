# CalibCore

**CalibCore** is a modular **intrinsic camera calibration** framework in **C++20**. It combines **OpenCV** (image I/O, target detection, subpixel refinement) with **Ceres Solver** (nonlinear bundle adjustment) so you can swap **calibration targets**, **camera projection / distortion models**, and **solver settings** without rewriting pipeline code.

The project targets **offline calibration**, **model comparison**, **dataset benchmarking**, and **repeatable batch runs** driven by YAML/JSON configuration. Outputs include structured **JSON**, optional **EEPROM** binaries, and (with debug mode) **visual diagnostics** and timing profiles.

---

## Table of contents

- [Getting started](#getting-started)
- [What this software provides](#what-this-software-provides)
- [Repository layout](#repository-layout)
- [Architecture at a glance](#architecture-at-a-glance)
- [Requirements and build](#requirements-and-build)
- [Applications](#applications)
  - [`CalibCore`](#calibcore-main-application)
  - [`calib_render` (Python)](#calib_render-python-bridge)
- [End-to-end pipeline](#end-to-end-pipeline)
- [Configuration](#configuration)
- [Command reference](#command-reference-calibcore)
- [Module IDs](#module-ids)
- [Target config file](#target-config-file-yamljson)
- [Output artifacts](#output-artifacts)
- [Example workflows](#example-workflows)
- [Scripts and benchmarks](#scripts-and-benchmarks)
- [Understanding quality signals](#understanding-quality-signals)
- [Troubleshooting](#troubleshooting)
- [Development](#development-workflow)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
- [Extending the system](#extending-the-system)
- [License](#license)

---

## Getting started

Use this as a quick "clone -> build -> run -> test" path from a clean machine.

### 1) Install system dependencies (Ubuntu / WSL2)

```bash
sudo apt update
sudo apt install -y build-essential ninja-build cmake pkg-config \
  libopencv-dev libceres-dev libgtest-dev python3 python3-pip
```

### 2) Clone and build

```bash
git clone <your-repo-url> CalibCore
cd CalibCore
cmake --preset default --fresh
cmake --build --preset default --parallel
```

### 3) Run a calibration

Use one of the sample configs and image sets in `tests/test_images/`:

```bash
./build/default/CalibCore \
  --config tests/test_images/run_checkerboard.yaml \
  --image tests/test_images/Checkerboard
```

Expected outputs are written under `outputs/` (JSON always, EEPROM when converged, plus debug artifacts when enabled).

### 4) Run tests

```bash
ctest --preset default --output-on-failure
```

### 5) (Optional) Run the desktop GUI

```bash
pip install -e ".[gui]"
./scripts/run_calibcore_gui.sh
```

Or via module entrypoint:

```bash
python -m calibcore_gui
```

### 6) (Recommended) Enable formatting/lint checks

```bash
pip install pre-commit
pre-commit install
pre-commit run --all-files
```

### Golden paths (copy-paste)

**Checkerboard** (bundled images):

```bash
./build/default/CalibCore \
  --config tests/test_images/run_checkerboard.yaml \
  --image tests/test_images/Checkerboard
```

**ChArUco** — use `tests/test_images/run_charuco.yaml` and point `--image` at a folder of your captures (no ChArUco set is bundled; geometry must match `target_geometry` and `paths.target_config`).

**Compare all models** — start from a working single-model config, set `mode: compare-all` and enable `pipeline.debug` if you want `outputs/calibration_model_comparison.json`:

```bash
./build/default/CalibCore --dump-default-config > /tmp/compare.yaml
# Edit /tmp/compare.yaml: set mode: compare-all, modules, paths, target_geometry, pipeline.debug: true
./build/default/CalibCore --config /tmp/compare.yaml --image tests/test_images/Checkerboard
```

---

## What this software provides

- **Pluggable targets:** checkerboard, ChArUco, AprilTag, symmetric / asymmetric circle grids, plain ArUco grid, and DoE (diffraction) — each with a dedicated detector implementation.
- **Many camera models:** pinhole variants, Brown–Conrady (and thin prism), radial polynomial, Kannala–Brandt fisheye, division model, omni / double-sphere / EUCM, Scaramuzza omnidirectional, rational function, generic B-spline, and more.
- **One solver backend:** Ceres, with extensive **YAML-exposed** options (bounds, robust loss, outlier rejection, trust-region settings).
- **Quality before optimization:** per-target **detection quality** evaluation; optional **frame-quality** gates (blur / exposure) and **checkerboard** geometry checks via config.
- **Production-style outputs:** always **JSON** + **EEPROM** + a **console summary**; optional rich **viz**, **HTML/Markdown** summaries, and **runtime profile** when `--debug` is set.
- **Model benchmarking:** `--mode compare-all` runs every registered camera model and ranks by reprojection error (with optional comparison JSON in debug mode).
- **Library-first design:** core logic lives in static libraries; the main executable orchestrates; tests and optional tools link the same code.
- **Python bridge:** `calib_render.so` exposes projection helpers for synthetic benchmarks and tooling (ctypes, no pybind11 requirement).

---

## Repository layout

| Location | Purpose |
|----------|---------|
| `include/calib/core/` | Shared types, `CalibrationRunConfig`, `ModuleFactory`, `CalibrationOrchestrator`, `DetectionPipeline`, `FrameQualityFilter`, logging |
| `include/calib/core/interfaces/` | Abstract APIs: `ITargetDetector`, `ICameraModel`, `ISolverBackend`, `IEepromLayout` |
| `src/core/` | Factory registration, orchestrator, config load/save, detection pipeline |
| `src/targets/` | Checkerboard, ChArUco, AprilTag, circle grids, ArUco grid, DoE detectors |
| `src/models/` | Camera model implementations |
| `src/solvers/` | Ceres backend + Ceres options wiring from YAML |
| `src/eeprom/` | EEPROM layout encoders |
| `apps/CalibCore/` | Sources for the `CalibCore` executable (entrypoint, viz, Ceres flags, shared I/O helpers) |
| `bindings/` | `calib_render` shared library for Python |
| `tests/` | Unit tests, application integration shell script, test images |
| `scripts/` | Benchmarks, tuning, synthetic dataset generation, utilities |
| `docs/` | Architecture diagrams, Ceres options, configuration layers |

**CMake targets:** static libraries `calib-core`, `calib-targets`, `calib-models`, `calib-solvers`, `calib-eeprom`; executable `CalibCore`; shared library `calib_render` (output name `calib_render.so` on Linux). See **[`docs/architecture.md`](docs/architecture.md)** for dependency graphs and Mermaid diagrams.

---

## Architecture at a glance

1. **Inputs:** one or more images (directory for most targets; **DoE** uses `--image` with a single file), plus a **run config** (`CalibrationRunConfig`) and optional **target config** (geometry constants).
2. **Detection:** optional frame-quality / CLAHE on the **full-resolution** image, per-frame **timeout**, optional **parallel** detection pool — implemented in `runParallelTargetDetection` (same path as the main application and `CalibrationOrchestrator`).
3. **Detection quality:** target-specific `evaluate()` gate (e.g. enough points, checkerboard rules, DoE spot count).
4. **Solve:** build `CalibrationProblem` with initial intrinsics from image size + model schema; optimize with Ceres via `ProjectionModelAdapter` wrapping `ICameraModel::project`.
5. **Outputs:** JSON, EEPROM, and a text summary on stdout; optional overlays and reports when `--debug` is enabled.

Coordinate conventions (OpenCV-style camera frame, target 3D points, distortion direction) are documented in header comments under `include/calib/core/`.

---

## Requirements and build

**Environment:** Linux (Ubuntu / WSL2 recommended), CMake ≥ 3.25, Ninja, GCC or Clang with **C++20**.

**Dependencies:**

- OpenCV (core, calib3d, imgcodecs, imgproc, aruco)
- Ceres Solver
- GoogleTest (for unit tests)

**Ubuntu / WSL packages:**

```bash
sudo apt update
sudo apt install -y build-essential ninja-build cmake pkg-config \
  libopencv-dev libceres-dev libgtest-dev
```

**Configure and build:**

```bash
cmake --preset default
cmake --build --preset default
```

**Tests:**

```bash
ctest --preset default --output-on-failure
```

(From the repository root; presets are defined in `CMakePresets.json`.)

---

## Applications

### `CalibCore` (main application)

`CalibCore` is the **primary** entry point: run the full pipeline and **always** write `outputs/calibration_result.json` and `outputs/calibration_eeprom.bin`, and print a **human-readable summary** (detection quality, convergence, RMS/max reprojection, intrinsics, distortion, per-frame diagnostics). Paths are relative to the **current working directory**. With `--debug`, it also writes visualization, summaries, and profiling under `outputs/`.

**Command line:** `--config <run.yaml>` and `--image <path>`. All solver, pipeline, and module options live in the YAML/JSON file. Set `paths.image_input` to `directory` or `file`, or leave it empty for auto (`doe` → single file; other targets → folder).

| `paths.image_input` | `--image` must be |
|---------------------|-------------------|
| `file` (or auto with `target: doe`) | A single image file |
| `directory` (or auto with any non-DoE target) | A folder of images |

**Minimal run (checkerboard folder):**

```bash
./build/default/CalibCore --config my_run.yaml --image ./images
```

**DoE (single image):**

```bash
./build/default/CalibCore --config doe_run.yaml \
  --image tests/test_images/DoE/simulate_model1.png
```

(`doe_run.yaml` should set `target: doe`; `paths.image_input` can be omitted — auto selects `file`.)

**Discover options and module IDs:**

```bash
./build/default/CalibCore --help
./build/default/CalibCore --dump-default-config   # full default YAML to stdout
```

**Input expectations:**

- For **directory** mode, images are read as files, sorted by **filename**.
- Prefer many **poses** (tilt, distance, coverage across the image) for stable intrinsics.
- Set **rows**, **cols**, and **physical sizes** (meters) consistently with the printed target.

Details: [Command reference](#command-reference-calibcore), [configuration](#configuration), [outputs](#output-artifacts).

---

### `calib_render` (Python bridge)

Building the project produces **`calib_render.so`** (Linux), loaded by **`scripts/calib_render.py`** via ctypes. It is used for **synthetic image generation** and benchmarks (projection with calibrated parameters), not for replacing the main executable on real datasets. See script docstrings and `docs/synthetic_datasets.md` where referenced.

---

## End-to-end pipeline

1. Load **run config** from `--config` (defaults merged with YAML/JSON).
2. Resolve **target geometry** (`rows` / `cols` / sizes, optional `paths.target_config`).
3. **Load frames** from the `--image` path (`paths.image_input` selects file vs directory).
4. **Detect** features per frame (resize, optional frame quality, timeout, parallelism).
5. **Evaluate** detection quality; if invalid, solver may be skipped with a clear message.
6. **Build problem** and **optimize** (single model, or **compare-all**).
7. **Export** JSON, EEPROM, and console summary (optional viz and reports with `--debug`).

AprilTag runs may try multiple **layout column** guesses and pick the best RMS.

---

## Configuration

Use a single **OpenCV FileStorage**-compatible **YAML or JSON** file (`--config`) as the main knob store. The only other CLI arguments are `--image`, `--help`, and `--dump-default-config`.

**Recommended nested sections:**

| Section | Purpose |
|---------|---------|
| `modules` | `target`, `camera_model`, `solver`, `eeprom_layout` |
| `paths` | `image_input`, `images_dir` (optional legacy), `target_config` |
| `target_geometry` | `rows`, `cols`, `square_size` |
| `solver` | iterations, robust loss, focal/skew/distortion bounds, per-point outlier pass, optional whole-frame outlier rejection ([`docs/frame_outlier_rejection.md`](docs/frame_outlier_rejection.md)), **Ceres** mirror keys |
| `pipeline` | `log_level`, `debug`, `detection_timeout_ms`, `parallel_detections`, `detect_workers`, frame cache, optional **`frame_quality`**, optional **`checkerboard`** |

**Legacy flat keys** at the file root remain supported for older experiment files.

Generate a default template (values only, minimal comments):

```bash
./build/default/CalibCore --dump-default-config > my_run.yaml
```

**Commented reference (every key explained):** [`configs/calibration_run_config_reference.yaml`](configs/calibration_run_config_reference.yaml).

**Whole-frame outlier rejection** (optional; drop bad views then re-solve): **[`docs/frame_outlier_rejection.md`](docs/frame_outlier_rejection.md)**.

**Per-target examples** (ready-to-edit `run_<target>.yaml` files for manual runs): [`tests/test_images/README.md`](tests/test_images/README.md#per-target-sample-run-configs-run_targetyaml).

Deeper reference: **[`docs/configuration_layers.md`](docs/configuration_layers.md)** (layers: run config vs target config vs detector internals). Ceres field list: **[`docs/ceres_solver_options.md`](docs/ceres_solver_options.md)**.

---

## Command reference (`CalibCore`)

### Command line

- `--config <path>` — YAML/JSON run configuration (all solver, pipeline, module, and geometry options)
- `--image <path>` — input folder or single file; interpretation from `paths.image_input` (or auto from `target`)
- `--dump-default-config` — print full default YAML to stdout and exit
- `--help`, `-h` — short usage

Everything else (`mode`, `modules.*`, `solver.*`, `pipeline.*`, `target_geometry`, Ceres keys, etc.) is set **only** in the config file — use `--dump-default-config` as the template.

### Typical YAML keys (see dump-default-config)

- `mode`, `modules` (`target`, `camera_model`, `solver`, `eeprom_layout`)
- `paths` (`image_input`, `target_config`, optional `images_dir`)
- `target_geometry` (`rows`, `cols`, `square_size`)
- `solver` — iterations, bounds, outlier rejection, `ceres_*` mirror fields
- `pipeline` — `log_level`, `debug`, `detection_timeout_ms`, `parallel_detections`, `detect_workers`, frame cache, `frame_quality`, `checkerboard`

---

## Module IDs

### Target detectors

- `checkerboard`
- `charuco`
- `apriltag`
- `circular`
- `asymmetric_circles`
- `aruco_grid`
- `doe`

Sample run YAMLs for each id live under [`tests/test_images/`](tests/test_images/README.md#per-target-sample-run-configs-run_targetyaml) (`run_<target>.yaml`).

**DoE notes** (module id `doe`):

- DoE is a **diffraction-order** target, not a rigid translated planar board like a chess grid.
- Geometry is integer order pairs `(m, n)` (labeled from a **centre anchor**), not planar `rows`×`cols`. The detector picks a centre (bright zero-order region), infers lattice steps, and **BFS-labels** orders. Quality typically requires **enough** labeled spots per the detector’s rules (see `DoETargetDetector::evaluate`).
- **2D grating (normal incidence):** with wavelength λ and periods `d_x`, `d_y` (µm), direction sines `u_x = mλ/d_x`, `u_y = nλ/d_y` with `u_x²+u_y² < 1`, then `u_z = √(1−u_x²−u_y²)` and target rays are proportional to `(u_x/u_z, u_y/u_z, 1)`. Spacing between orders is **not** uniform like a fixed dot pitch.
- **Correspondence ids:** `pointId` encodes integer lattice offsets from the anchor so a physical order can map consistently across frames when labeling is stable.
- Override **`lambda_um`**, **`period_x_um`**, **`period_y_um`** via `--target-config` under a `doe:` block (see [Target config](#target-config-file-yamljson)). Do **not** use planar `rows` / `cols` / pitch fields under `doe:` for diffraction geometry.
- The solver path for DoE uses **rotation-heavy** constraints appropriate to this target; use **`paths.image_input: file`** (or auto) with a single file on `--image` (see [Applications](#applications)).

**Detector implementation summary (OpenCV-centric):**

| Target | Notes |
|--------|--------|
| `checkerboard` | `findChessboardCornersSB` with fallback + `cornerSubPix` |
| `charuco` | ArUco detect + `interpolateCornersCharuco` + refinement |
| `apriltag` | `DICT_APRILTAG_36h11`, AprilTag-style corner refinement |
| `circular` | `findCirclesGrid` with clustering; optional CLAHE interaction with global pipeline CLAHE |
| `asymmetric_circles` | `findCirclesGrid` with `CALIB_CB_ASYMMETRIC_GRID` |
| `aruco_grid` | OpenCV `GridBoard` (markers only, `DICT_4X4_50`) |
| `doe` | Blob detection, lattice inference, BFS labeling, grating equation for 3D rays |

### Camera models

`pinhole`, `brown_conrady`, `brown_conrady_thin_prism`, `pinhole_radtan_dual`, `radial_poly_cam`, `kannala_brandt_fisheye`, `opencv_fisheye`, `division_distortion`, `pinhole_radial_symmetric`, `omni`, `double_sphere`, `eucm`, `scaramuzza_ocam`, `rational_function`, `generic_bspline`

### Solver backends

- `ceres`

### EEPROM layouts

- `basic_v1`

---

## Target config file (YAML/JSON)

Optional file passed via `--target-config` or `paths.target_config` in the run config. Contains a `common` block and per-target sections (`charuco`, `apriltag`, `circular`, `doe`, …).

Example:

```yaml
common:
  rows: 6
  cols: 9
  square_size_m: 0.025

charuco:
  rows: 6
  cols: 9
  square_size_m: 0.025
  marker_size_m: 0.0175

apriltag:
  tag_size_m: 0.02
  tag_spacing_m: 0.005
  layout_columns: 12
  layout_rows: 8

circular:
  rows: 7
  cols: 7
  square_size_m: 0.02

doe:
  lambda_um: 0.6328
  period_x_um: 43.9
  period_y_um: 43.9
```

---

## Output artifacts

### Always (cwd-relative)

- **`outputs/calibration_result.json`** — convergence, solver summary, quality metrics, intrinsics, distortion vectors, per-frame diagnostics
- **`outputs/calibration_eeprom.bin`** — binary for the selected EEPROM layout
- **Stdout:** human-readable calibration summary (after the “Wrote JSON/EEPROM” lines)

### With `--debug` (additionally)

- **`outputs/viz/`** — overlays, coverage map, `report.txt`, charts; compare-all adds extra comparison charts
- **`outputs/calibration_summary.md`**, **`outputs/calibration_summary.html`**
- **`outputs/runtime_profile.json`**
- **`outputs/calibration_model_comparison.json`** — only in **`compare-all`** mode with **`--debug`**

---

## Example workflows

### Fast iteration

Create `fast.yaml` from `--dump-default-config`, set `modules`, `solver.max_iterations`, `pipeline.debug`, then:

```bash
./build/default/CalibCore --config fast.yaml --image ./images
```

### Compare all camera models

Set `mode: compare-all` and `pipeline.debug: 1` in the YAML, then:

```bash
./build/default/CalibCore --config compare_all.yaml --image ./images
```

### Validate baseline intrinsics on new images (e.g. accelerated life)

After a normal calibration you have **`outputs/calibration_result.json`**. To score **new** captures (same target geometry and **`modules.camera_model`**) using those **stored** intrinsics and distortion—optimizing only per-frame poses—use **`mode: validate-intrinsics`** and point **`paths.reference_calibration_json`** at the baseline JSON. The report’s RMS / max reprojection error and **`reprojectionResiduals`** describe how well the legacy model fits the new data; **EEPROM is not written** in this mode.

```yaml
mode: validate-intrinsics
paths:
  reference_calibration_json: /path/to/baseline/calibration_result.json
modules:
  camera_model: pinhole_radtan_dual   # must match intrinsicModelId in the JSON
  # ... same target and geometry as baseline ...
```

Use the **same image resolution** as the baseline calibration (intrinsics are in pixel units). If you change resolution, rescale **`fx`/`fy`/`cx`/`cy`** in a copy of the JSON or run a fresh calibration at the new size.

---

## Scripts and benchmarks

### Synthetic benchmark (`scripts/benchmark_synthetic.py`)

End-to-end recovery benchmark under controlled conditions:

- Generates synthetic images for supported targets (`checkerboard`, `circular`, `doe`)
- Renders with **`calib_render`** / `CalibCamera` using known ground-truth intrinsics (default GT projection uses the **`brown_conrady`** model path)
- Runs **`CalibCore`** across selected camera models
- Writes CSVs and a Markdown report (timestamps under `outputs/benchmarks/...`)

System packages: `python3-opencv`, `python3-numpy` (or use **`uv`** from repo root: `uv sync`, `uv run python scripts/benchmark_synthetic.py --help`).

Useful flags: `--camera-models pinhole,brown_conrady,...`, `--targets checkerboard`, `--max-iterations 1000`, `--frames-per-target`, `--image-width`, `--image-height`. Interpret CSV columns such as `fx_rel_err_pct` / `fy_rel_err_pct` and `forward_dist_l2` vs GT when non-zero distortion is used.

### Optuna tuning (`scripts/tune_calibration_hyperparams.py`)

Searches **solver** settings (iterations, robust loss, focal/skew/distortion bounds, outlier rejection, **Ceres** knobs) and optional **pipeline** fields (timeouts, frame-quality, checkerboard thresholds — see `_DEFAULT_PIPELINE_TUNABLE_SPACE` in the script). Each trial writes **`optuna_run_config.yaml`** and runs:

`CalibCore --config <that file> --image <image_dir_or_file>`

`--export-best` can write `<stem>_run_config.yaml` beside the JSON. Default **`--ceres-search safe`** samples from `scripts/ceres_optuna_defaults.py`. Install: `uv pip install -e ".[tune]"` (Optuna + PyYAML). Reads **`outputs/calibration_result.json`** after each run. Use **`--storage sqlite:///...`** to resume. Objective aggregates per-camera RMS (`--objective mean|max|blend`).

### Radial-polynomial synthetic dataset (`scripts/generate_radial_poly_synthetic_dataset.py`)

All-in-one pack for **`radial_poly_cam`** benchmarking (multiple targets, optional sensor realism). See **`docs/synthetic_datasets.md`** for defaults and prerequisites (built `calib-render`).

### Committed assets (`tests/test_images/synthetic/`)

| Asset / script | Role |
|----------------|------|
| `radial_poly_gt_intrinsics_100.csv` | 100 synthetic `radial_poly_cam` profiles |
| `scripts/gen_radial_poly_gt_intrinsics_csv.py` | Regenerate CSV |
| `scripts/generate_calibration_images_from_gt_csv.py` | Render PNG packs (set `CALIB_RENDER_SO`) |
| `scripts/run_compare_all_sweep.py` | `CalibCore --mode compare-all` sweep → CSV + `SUMMARY.md` |
| `scripts/synthetic_gt_recovery_eval.py` | Compare solved intrinsics to `camera_gt.json` per model |

Full commands and paths: **`tests/test_images/synthetic/README.md`**.

---

## Understanding quality signals

- **Lower RMS** reprojection error is generally better; watch **max** error for outliers.
- Use **`coverage_map.png`** (debug) to verify spatial coverage.
- **`report.txt`** in `viz/` aggregates detection and solver context.
- Dataset quality (poses, lighting, target dimensions) dominates; tuning the optimizer cannot fix bad data.

### Intrinsic uncertainty (optional, `solver.compute_intrinsic_covariance: 1`)

When enabled, the Ceres solver requests a **marginal covariance** of the **intrinsics** and **forward distortion** parameters after the final bundle-adjustment solve (Gauss–Newton / Levenberg–Marquardt approximation). The report JSON includes `intrinsicUncertainty` with approximate **one-sigma standard errors** (`fxStdDev`, `fyStdDev`, `cxStdDev`, `cyStdDev`, `skewStdDev`, `forwardDistortionStdDev`) and `intrinsicsStdDevSpreadRatio`.

**How to interpret**

- **Standard errors** — Square roots of the diagonal of the **marginal covariance** block for those parameters. **Smaller** values usually mean the data informed that parameter more tightly **in this parameterization and gauge**. They are **not** a substitute for a full metrology study; they depend on the Ceres formulation (numeric differentiation, bounds, robust loss).
- **Gauge** — Bundle adjustment has **unobservable directions** (similarity / coordinate freedom) unless fixed by constraints. Bounds and the Schur structure affect whether the covariance is numerically well-defined. If `valid` is **false**, read **`failureReason`** (often singular or ill-conditioned information). **Pose-only** solves (`fix_intrinsics_and_distortion`) skip covariance for intrinsics by design.
- **`intrinsicsStdDevSpreadRatio`** — `max(std dev) / min(std dev)` over the five intrinsic parameters. A **large** ratio suggests **uneven observability** (some parameters much less constrained than others), which can happen with **degenerate motion** or **poor coverage**—often worth combining with coverage maps and RMS, not used alone as pass/fail.
- **Downstream use** — Your host system can combine these with reprojection RMS, coverage, and plant limits; CalibCore does not apply pass/fail.

**Cost** — Extra linear-algebra work after the solve; leave off (`0`, default) unless you need the diagnostics.

---

## Troubleshooting

### `No readable images found`

- Confirm `--image` points at an existing directory (or file in `file` mode) with supported images
- Check permissions

### Detection timeout

- Increase `pipeline.detection_timeout_ms` in the config
- Verify `target_geometry` and `paths.target_config`
- Try `pipeline.parallel_detections: 0` when debugging

### Poor convergence / high error

- More diverse viewpoints; verify **meters** and board geometry
- Try another camera model or `mode: compare-all`
- Adjust focal/distortion bounds and `solver.max_iterations`

### Unstable distortion coefficients

- Tighten bounds; improve edge/corner coverage; use compare-all to compare models

---

## Development workflow

### Formatting and pre-commit

```bash
sudo apt install -y pre-commit clang-format clang-tidy
pre-commit install
pre-commit run --all-files
```

`clang-tidy` hook expects `build/default/compile_commands.json` — configure with `cmake --preset default` first.

Clean generated artifacts: `./scripts/clean_artifacts.sh`

### Code documentation

Headers under `include/calib/` use Doxygen-style comments (`@file`, `@brief`, `@ref`). Document interface contracts and coordinate conventions when adding modules.

### Testing

```bash
ctest --preset default --output-on-failure
./build/default/tests/test_module_factory   # example direct run
```

**Application integration:** `tests/app_integration_tests.sh` exercises the main binary end-to-end (requires built `CalibCore` and fixture generator).

```bash
./tests/app_integration_tests.sh \
  ./build/default/CalibCore \
  ./build/default/tests/generate_checkerboard_fixtures
```

### Static analysis and sanitizers

```bash
cmake --preset analyze
cmake --build --preset analyze
ctest --preset analyze --output-on-failure
```

```bash
cmake --preset asan-ubsan
cmake --build --preset asan-ubsan
ctest --preset asan-ubsan --output-on-failure
```

### CI

GitHub Actions runs pre-commit (format + tidy), default build/test, analyze preset, and ASan/UBSan build/tests.

---

## Extending the system

1. Implement the relevant interface in `include/calib/core/interfaces/`
2. Add concrete code under `include/calib/...` and `src/...`
3. Register the new module ID in `src/core/ModuleFactory.cpp`
4. Add tests and document the new ID here and in `--help` expectations

---

## License

This project is licensed under the **GNU General Public License v3.0** — see the `LICENSE` file at the repository root.
