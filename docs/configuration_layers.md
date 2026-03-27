# Configuration

This document is the **single reference** for run files, how they relate to code, and application vs library behavior. Example snippets can live under `configs/` (see that folder’s `README.md`).

## Run file quick start

`CalibCore` accepts OpenCV YAML/JSON via `--config`. The only other run argument is `--image` (folder or file; see `paths.image_input`).

**Generate a commented default:**

```bash
./build/default/CalibCore --dump-default-config > default_run.yaml
```

**Run:**

```bash
./build/default/CalibCore --config default_run.yaml --image ./images
```

### Nested layout (recommended)

The canonical YAML groups options under:

| Section | Contents |
|--------|----------|
| `modules` | `target`, `camera_model`, `solver`, `eeprom_layout` |
| `paths` | `image_input`, `images_dir` (optional), `target_config` |
| `target_geometry` | `rows`, `cols`, `square_size` |
| `solver` | Ceres bounds, robust loss, per-point outlier pass, optional whole-frame outlier rejection ([`frame_outlier_rejection.md`](frame_outlier_rejection.md)) |
| `pipeline` | logging, `debug`, detection timeout, parallelism, frame cache, optional `frame_quality`, optional `checkerboard` |

**Legacy:** flat keys at the YAML root (no nested maps) still work for older scripts.

**YAML tip:** paths that start with `.` (e.g. `.cache/...`) must be **quoted** so OpenCV does not parse them as numbers.

---

## Conceptual layers

CalibCore separates **what to run** (modules, paths, solver bounds) from **detector-only geometry files** and **code defaults**.

### 1. `CalibrationRunConfig` (executable + library)

Loaded from OpenCV YAML/JSON via `--config`, then optionally overridden by command-line flags. Single source of truth for:

- **Module ids:** `target`, `camera_model`, `solver`, `eeprom_layout`
- **Paths:** `images_dir`, optional `target_config`
- **Target grid:** `rows`, `cols`, `square_size_meters`, etc.
- **Solver:** `SolverOptions` (iterations, focal bounds, Ceres knobs, robust loss, per-point outliers, optional whole-frame outlier rejection — see [`frame_outlier_rejection.md`](frame_outlier_rejection.md); optional marginal intrinsic uncertainty via `compute_intrinsic_covariance` — see [README](../README.md) *Intrinsic uncertainty* subsection)
- **Pipeline:** `PipelineSettings` — detection timeouts, parallelism, frame-quality gates, CLAHE, checkerboard geometry thresholds after detection

The application validates the merged config with `validateCalibrationRunConfig()` (focal bounds, positive detection timeout, CLAHE parameters, non-negative `detect_workers`).

### 2. Target config file (`target_config`)

Optional **OpenCV FileStorage** YAML/JSON referenced by `paths.target_config` or the equivalent `--target-config` flag. Supplies **detector-specific geometry and constants** not carried on `TargetFactoryOptions` alone (e.g. AprilTag layout, DoE periods). The application merges this into `TargetFactoryOptions` before `createTargetDetector(...)`.

### 3. `TargetFactoryOptions` (code API)

Struct passed to `createTargetDetector(id, options)` / `createTargetDetector(id, options, runConfig)`:

- Grid size, physical sizes, tag spacing, DoE wavelengths/periods, etc.

**Checkerboard** quad/homography gates and **circular** “skip internal CLAHE when global CLAHE is on” are **not** fields on `TargetFactoryOptions`. They come from `CalibrationRunConfig.pipeline` (checkerboard + `frame_quality.clahe_enabled`) via the three-argument factory overload so the executable and library stay aligned.

### 4. Detector internals

OpenCV flags, subpixel windows, blob filters, and other fixed implementation details live in the detector classes unless explicitly exposed through `target_config` or future `CalibrationRunConfig` fields.

### 5. Library vs executable detection

- **`CalibrationOrchestrator::run()`** — synchronous `detect()` per frame (tests, minimal integrations).
- **`CalibrationOrchestrator::runWithPipelineSettings()`** and **`runParallelTargetDetection()`** — same behavior as the main application: optional frame-quality + CLAHE, per-frame timeout, optional thread pool.

The **CalibCore** executable additionally handles compare-all mode, AprilTag layout search, JSON/EEPROM/viz outputs, and profiling — not wrapped by `CalibrationOrchestrator`.

Implementation: `include/calib/core/DetectionPipeline.hpp`.

---

**Broader architecture (Mermaid diagrams):** [`architecture.md`](architecture.md).
