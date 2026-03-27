# Whole-frame outlier rejection (solver)

CalibCore’s Ceres bundle adjustment can optionally **remove entire calibration views** after a solve, then **re-optimize** with warm-started intrinsics. This addresses cases where **one bad image poisons the whole calibration**: wrong pose, bad association, or severe blur can yield a large per-frame mean reprojection error even when the usual **per-point** outlier pass (percentile-based) does not remove enough points.

For YAML keys and defaults, see **`configs/calibration_run_config_reference.yaml`** (search for `frame_outlier_`).

## Relation to other robustness tools

| Mechanism | What it does |
|-----------|----------------|
| Huber / robust loss | Down-weights large residuals during optimization. |
| Per-point outlier pass (`outlier_rejection`, `outlier_percentile`, …) | Drops **individual points** above a percentile threshold, then re-solves. |
| **Whole-frame rejection** (`frame_outlier_*`) | Drops **entire frames** (views) whose **mean RMS** is an outlier vs other frames, then re-solves. |

Use together: robust loss + point outliers handle spot noise; whole-frame rejection handles **globally bad views**.

## When it applies

- **Enabled** only when `frame_outlier_rejection: 1` and the Ceres path is used for **non-DoE** multi-frame targets.
- **Ignored** for **DoE** (single-frame target).
- If **`fix_intrinsics_and_distortion`** is on (e.g. validate-intrinsics), intrinsics stay fixed; whole-frame rejection can still drop bad views and re-optimize **poses** only.

## Algorithm (high level)

1. Run bundle adjustment (and the optional per-point outlier pass if enabled).
2. For each remaining frame, compute **mean RMS** reprojection error in pixels.
3. Let `median` = median of those per-frame RMS values.
4. **Threshold** = `max(median × frame_outlier_rms_median_multiplier, frame_outlier_min_absolute_rms_px)`.
5. Drop frames with RMS **above** the threshold, provided at least `frame_outlier_min_remaining_frames` frames remain (and the solver’s minimum frame count is satisfied).
6. If anything was dropped and **outer passes** remain (`frame_outlier_max_passes`), re-build the problem: **intrinsics** are taken from the last solution; **extrinsics** are re-initialized for the new frame set.
7. Repeat until no drop occurs or the pass limit is reached.

Logs: dropped frames are reported at `warn` with `solver.ceres: frame_outlier_drop` and frame id / RMS / threshold.

## Tuning

- **`frame_outlier_rms_median_multiplier`** — Higher values remove **fewer** frames (only extreme outliers). Typical starting range: **3–8**; default in reference is **5**.
- **`frame_outlier_min_absolute_rms_px`** — Stops the threshold from being tiny when all frames are very good; avoids over-pruning. **2–5 px** is a reasonable range depending on detector noise.
- **`frame_outlier_min_remaining_frames`** — Safety: never go below this many views after dropping.
- **`frame_outlier_max_passes`** — Total BA rounds (initial + redos). **2** means one redo after a drop; increase only if you expect multiple bad batches.

## Legacy YAML

Flat keys at the **root** of the run file (same names as under `solver:`) are still supported: `frame_outlier_rejection`, `frame_outlier_max_passes`, etc.

## See also

- `docs/ceres_solver_options.md` — Ceres `Solver::Options` mirror.
- `docs/configuration_layers.md` — How run YAML maps to `CalibrationRunConfig` / `SolverOptions`.
