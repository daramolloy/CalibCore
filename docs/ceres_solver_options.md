# Ceres solver options (CalibCore)

All supported knobs live under `calib::core::SolverOptions::ceres` (`CeresOptimizerSettings` in `include/calib/core/Types.hpp`). They map to `ceres::Solver::Options` in `src/solvers/CeresSolverOptionsWire.cpp`.

## Configuration surfaces

| Surface | Location |
|--------|-----------|
| **YAML / JSON** | Under `solver:` (nested) or legacy flat keys `ceres_*` at file root — see `CalibCore --dump-default-config` |
| **Optuna** | `scripts/tune_calibration_hyperparams.py` + `scripts/ceres_optuna_defaults.py` (`--ceres-search safe` default: trust-region–friendly subset; `exhaustive` = full wired grid) |

**Booleans in YAML** use `0` or `1` for OpenCV `FileStorage` compatibility.

**Empty strings** for `ceres_dense_linear_algebra_library_type` / `ceres_sparse_linear_algebra_library_type` mean: *do not override* the Ceres build default when wiring. The tuning script **omits** the corresponding `ceres_*` field when the sampled value is `""`.

## Fields we wire (high level)

- **Minimizer family:** `minimizer_type`, line-search direction / type / interpolation, Wolfe/Armijo parameters, LBFGS rank, BFGS eigenvalue scaling.
- **Trust region:** `trust_region_strategy_type`, `dogleg_type`, non-monotonic steps, radii, LM diagonal clamps, invalid-step budget.
- **Stopping:** `function_tolerance`, `gradient_tolerance`, `parameter_tolerance`, `max_solver_time_in_seconds` (plus top-level `max_iterations` → `max_num_iterations`).
- **Linear algebra:** `linear_solver_type`, `preconditioner_type`, `visibility_clustering_type`, dense/sparse backend library types (optional empty), `linear_solver_ordering_type`, Schur / mixed precision / refinement / inner linear iterations, SPSE options, `eta`, `jacobi_scaling`.
- **Inner iterations** (trust region): `use_inner_iterations`, `inner_iteration_tolerance` — *ordering is not exposed* (would need a `ParameterBlockOrdering` tied to the `Problem`).
- **Logging:** `logging_type`, `minimizer_progress_to_stdout`.
- **Gradient checker:** `check_gradients` and related numeric check options.
- **Debug dump:** `trust_region_problem_dump_*` (comma-separated iteration list, directory, format `TEXTFILE`/`CONSOLE`).
- **Threads:** `num_threads` (`<= 0` → `hardware_concurrency`, minimum 1).

## Not exposed (need `Problem` / residual structure)

Ceres options that require non-scalar configuration are **not** in YAML or argv:

- `linear_solver_ordering` (`std::shared_ptr<ParameterBlockOrdering>`)
- `inner_iteration_ordering`
- `residual_blocks_for_subset_preconditioner` (for `preconditioner_type == SUBSET`)

Using `SUBSET` without configuring those residual blocks is unsupported from config files; pick another preconditioner or extend the C++ loader.

## Ceres reference

- Headers: `/usr/include/ceres/solver.h`, `ceres/types.h`
- Docs: <http://ceres-solver.org/nnls_solving.html#solver-options>

Enum string values must match Ceres `StringTo*` parsers (e.g. `DENSE_SCHUR`, `TRUST_REGION`, `SILENT`).
