"""Ceres Optuna search spaces for ``tune_calibration_hyperparams.py``.

Two profiles are exported:

* ``CERES_OPTUNA_SEARCH_SPACE_SAFE`` — default in the tuner. Omits line-search minimizer
  knobs, gradient checks, problem dumps, and backend choices that often yield **immediate
  Ceres FAILURE** (e.g. CUDA without a GPU, sub-second ``max_solver_time``) when combined
  at random.

* ``CERES_OPTUNA_SEARCH_SPACE_EXHAUSTIVE`` — full Cartesian-style grid over almost every
  wired ``--ceres-*`` flag (use ``--ceres-search exhaustive``). Useful for research, not
  recommended as the default.
"""

from __future__ import annotations

from typing import Any, Dict

# Trust-region bundle-adjustment friendly: no LINE_SEARCH minimizer, no dumps, no grad checks.
CERES_OPTUNA_SEARCH_SPACE_SAFE: Dict[str, Dict[str, Any]] = {
    # Omit ``SPARSE_NORMAL_CHOLESKY`` here: it requires a working SuiteSparse + compatible
    # ``ceres_sparse_linear_algebra_library_type`` pairing; without that Ceres often returns
    # FAILURE immediately (still available under ``--ceres-search exhaustive``).
    "ceres_linear_solver_type": {
        "type": "categorical",
        "choices": [
            "DENSE_SCHUR",
            "DENSE_QR",
            "DENSE_NORMAL_CHOLESKY",
            "SPARSE_SCHUR",
            "ITERATIVE_SCHUR",
        ],
    },
    # LM is the most reliable default for small bundle-adjustment problems; DOGLEG remains in
    # ``CERES_OPTUNA_SEARCH_SPACE_EXHAUSTIVE`` / ``--ceres-search exhaustive``.
    "ceres_trust_region_strategy_type": {
        "type": "categorical",
        "choices": ["LEVENBERG_MARQUARDT"],
    },
    "ceres_dogleg_type": {
        "type": "categorical",
        "choices": ["TRADITIONAL_DOGLEG", "SUBSPACE_DOGLEG"],
    },
    "ceres_use_nonmonotonic_steps": {"type": "categorical", "choices": [True, False]},
    "ceres_max_consecutive_nonmonotonic_steps": {"type": "int", "low": 1, "high": 15},
    # Never sample sub-second limits — those produced cost=-1 / 0 iterations in practice.
    "ceres_max_solver_time_in_seconds": {
        "type": "float",
        "low": 30.0,
        "high": 7200.0,
        "log": True,
    },
    "ceres_num_threads": {"type": "int", "low": 0, "high": 16},
    "ceres_function_tolerance": {
        "type": "float",
        "low": 1e-12,
        "high": 1e-3,
        "log": True,
    },
    "ceres_gradient_tolerance": {
        "type": "float",
        "low": 1e-16,
        "high": 1e-4,
        "log": True,
    },
    "ceres_parameter_tolerance": {
        "type": "float",
        "low": 1e-14,
        "high": 1e-4,
        "log": True,
    },
    "ceres_initial_trust_region_radius": {
        "type": "float",
        "low": 1e-4,
        "high": 1e4,
        "log": True,
    },
    "ceres_max_trust_region_radius": {
        "type": "float",
        "low": 1e2,
        "high": 1e16,
        "log": True,
    },
    "ceres_min_trust_region_radius": {
        "type": "float",
        "low": 1e-25,
        "high": 1e-4,
        "log": True,
    },
    "ceres_min_relative_decrease": {
        "type": "float",
        "low": 1e-8,
        "high": 0.5,
        "log": True,
    },
    "ceres_min_lm_diagonal": {"type": "float", "low": 1e-12, "high": 1e-2, "log": True},
    "ceres_max_lm_diagonal": {"type": "float", "low": 1e2, "high": 1e12, "log": True},
    "ceres_max_num_consecutive_invalid_steps": {"type": "int", "low": 1, "high": 15},
    "ceres_preconditioner_type": {
        "type": "categorical",
        "choices": [
            "IDENTITY",
            "JACOBI",
            "SCHUR_JACOBI",
            "SCHUR_POWER_SERIES_EXPANSION",
        ],
    },
    "ceres_visibility_clustering_type": {
        "type": "categorical",
        "choices": ["CANONICAL_VIEWS", "SINGLE_LINKAGE"],
    },
    "ceres_dense_linear_algebra_library_type": {
        "type": "categorical",
        "choices": ["", "EIGEN", "LAPACK"],
    },
    "ceres_sparse_linear_algebra_library_type": {
        "type": "categorical",
        "choices": ["", "SUITE_SPARSE", "EIGEN_SPARSE"],
    },
    "ceres_linear_solver_ordering_type": {
        "type": "categorical",
        "choices": ["AMD", "NESDIS"],
    },
    "ceres_use_explicit_schur_complement": {
        "type": "categorical",
        "choices": [True, False],
    },
    "ceres_dynamic_sparsity": {"type": "categorical", "choices": [True, False]},
    "ceres_use_mixed_precision_solves": {
        "type": "categorical",
        "choices": [True, False],
    },
    "ceres_max_num_refinement_iterations": {"type": "int", "low": 0, "high": 8},
    "ceres_min_linear_solver_iterations": {"type": "int", "low": 1, "high": 40},
    "ceres_max_linear_solver_iterations": {"type": "int", "low": 50, "high": 2000},
    "ceres_max_num_spse_iterations": {"type": "int", "low": 1, "high": 15},
    "ceres_use_spse_initialization": {"type": "categorical", "choices": [True, False]},
    "ceres_spse_tolerance": {"type": "float", "low": 0.01, "high": 1.0},
    "ceres_eta": {"type": "float", "low": 1e-4, "high": 1.0, "log": True},
    "ceres_jacobi_scaling": {"type": "categorical", "choices": [True, False]},
    "ceres_use_inner_iterations": {"type": "categorical", "choices": [True, False]},
    "ceres_inner_iteration_tolerance": {
        "type": "float",
        "low": 1e-6,
        "high": 0.1,
        "log": True,
    },
    "ceres_logging_type": {"type": "categorical", "choices": ["SILENT"]},
}

CERES_OPTUNA_SEARCH_SPACE_EXHAUSTIVE: Dict[str, Dict[str, Any]] = {
    "ceres_linear_solver_type": {
        "type": "categorical",
        "choices": [
            "DENSE_SCHUR",
            "DENSE_QR",
            "DENSE_NORMAL_CHOLESKY",
            "SPARSE_NORMAL_CHOLESKY",
            "SPARSE_SCHUR",
            "ITERATIVE_SCHUR",
            "CGNR",
        ],
    },
    "ceres_trust_region_strategy_type": {
        "type": "categorical",
        "choices": ["LEVENBERG_MARQUARDT", "DOGLEG"],
    },
    "ceres_minimizer_type": {
        "type": "categorical",
        "choices": ["TRUST_REGION", "LINE_SEARCH"],
    },
    "ceres_line_search_direction_type": {
        "type": "categorical",
        "choices": [
            "STEEPEST_DESCENT",
            "NONLINEAR_CONJUGATE_GRADIENT",
            "LBFGS",
            "BFGS",
        ],
    },
    "ceres_line_search_type": {"type": "categorical", "choices": ["ARMIJO", "WOLFE"]},
    "ceres_nonlinear_conjugate_gradient_type": {
        "type": "categorical",
        "choices": ["FLETCHER_REEVES", "POLAK_RIBIERE", "HESTENES_STIEFEL"],
    },
    "ceres_max_lbfgs_rank": {"type": "int", "low": 5, "high": 100},
    "ceres_use_approximate_eigenvalue_bfgs_scaling": {
        "type": "categorical",
        "choices": [True, False],
    },
    "ceres_line_search_interpolation_type": {
        "type": "categorical",
        "choices": ["BISECTION", "QUADRATIC", "CUBIC"],
    },
    "ceres_min_line_search_step_size": {
        "type": "float",
        "low": 1e-12,
        "high": 1e-4,
        "log": True,
    },
    "ceres_line_search_sufficient_function_decrease": {
        "type": "float",
        "low": 1e-6,
        "high": 0.5,
        "log": True,
    },
    "ceres_max_line_search_step_contraction": {
        "type": "float",
        "low": 1e-4,
        "high": 0.5,
        "log": True,
    },
    "ceres_min_line_search_step_contraction": {
        "type": "float",
        "low": 0.1,
        "high": 0.99,
    },
    "ceres_max_num_line_search_step_size_iterations": {
        "type": "int",
        "low": 1,
        "high": 100,
    },
    "ceres_max_num_line_search_direction_restarts": {
        "type": "int",
        "low": 1,
        "high": 20,
    },
    "ceres_line_search_sufficient_curvature_decrease": {
        "type": "float",
        "low": 0.1,
        "high": 0.999,
    },
    "ceres_max_line_search_step_expansion": {"type": "float", "low": 2.0, "high": 50.0},
    "ceres_dogleg_type": {
        "type": "categorical",
        "choices": ["TRADITIONAL_DOGLEG", "SUBSPACE_DOGLEG"],
    },
    "ceres_use_nonmonotonic_steps": {"type": "categorical", "choices": [True, False]},
    "ceres_max_consecutive_nonmonotonic_steps": {"type": "int", "low": 1, "high": 20},
    "ceres_max_solver_time_in_seconds": {
        "type": "float",
        "low": 1.0,
        "high": 86400.0,
        "log": True,
    },
    "ceres_num_threads": {"type": "int", "low": 0, "high": 16},
    "ceres_function_tolerance": {
        "type": "float",
        "low": 1e-12,
        "high": 1e-2,
        "log": True,
    },
    "ceres_gradient_tolerance": {
        "type": "float",
        "low": 1e-16,
        "high": 1e-4,
        "log": True,
    },
    "ceres_parameter_tolerance": {
        "type": "float",
        "low": 1e-14,
        "high": 1e-4,
        "log": True,
    },
    "ceres_initial_trust_region_radius": {
        "type": "float",
        "low": 1e-2,
        "high": 1e8,
        "log": True,
    },
    "ceres_max_trust_region_radius": {
        "type": "float",
        "low": 1e4,
        "high": 1e20,
        "log": True,
    },
    "ceres_min_trust_region_radius": {
        "type": "float",
        "low": 1e-40,
        "high": 1e-6,
        "log": True,
    },
    "ceres_min_relative_decrease": {
        "type": "float",
        "low": 1e-8,
        "high": 0.5,
        "log": True,
    },
    "ceres_min_lm_diagonal": {"type": "float", "low": 1e-12, "high": 1e-2, "log": True},
    "ceres_max_lm_diagonal": {"type": "float", "low": 1e6, "high": 1e34, "log": True},
    "ceres_max_num_consecutive_invalid_steps": {"type": "int", "low": 1, "high": 20},
    "ceres_preconditioner_type": {
        "type": "categorical",
        "choices": [
            "IDENTITY",
            "JACOBI",
            "SCHUR_JACOBI",
            "SCHUR_POWER_SERIES_EXPANSION",
            "CLUSTER_JACOBI",
            "CLUSTER_TRIDIAGONAL",
            "SUBSET",
        ],
    },
    "ceres_visibility_clustering_type": {
        "type": "categorical",
        "choices": ["CANONICAL_VIEWS", "SINGLE_LINKAGE"],
    },
    "ceres_dense_linear_algebra_library_type": {
        "type": "categorical",
        "choices": ["", "EIGEN", "LAPACK", "CUDA"],
    },
    "ceres_sparse_linear_algebra_library_type": {
        "type": "categorical",
        "choices": [
            "",
            "SUITE_SPARSE",
            "EIGEN_SPARSE",
            "ACCELERATE_SPARSE",
            "CUDA_SPARSE",
            "NO_SPARSE",
        ],
    },
    "ceres_linear_solver_ordering_type": {
        "type": "categorical",
        "choices": ["AMD", "NESDIS"],
    },
    "ceres_use_explicit_schur_complement": {
        "type": "categorical",
        "choices": [True, False],
    },
    "ceres_dynamic_sparsity": {"type": "categorical", "choices": [True, False]},
    "ceres_use_mixed_precision_solves": {
        "type": "categorical",
        "choices": [True, False],
    },
    "ceres_max_num_refinement_iterations": {"type": "int", "low": 0, "high": 10},
    "ceres_min_linear_solver_iterations": {"type": "int", "low": 0, "high": 50},
    "ceres_max_linear_solver_iterations": {"type": "int", "low": 10, "high": 2000},
    "ceres_max_num_spse_iterations": {"type": "int", "low": 1, "high": 20},
    "ceres_use_spse_initialization": {"type": "categorical", "choices": [True, False]},
    "ceres_spse_tolerance": {"type": "float", "low": 0.01, "high": 1.0},
    "ceres_eta": {"type": "float", "low": 1e-4, "high": 1.0, "log": True},
    "ceres_jacobi_scaling": {"type": "categorical", "choices": [True, False]},
    "ceres_use_inner_iterations": {"type": "categorical", "choices": [True, False]},
    "ceres_inner_iteration_tolerance": {
        "type": "float",
        "low": 1e-6,
        "high": 0.5,
        "log": True,
    },
    "ceres_logging_type": {
        "type": "categorical",
        "choices": ["SILENT", "PER_MINIMIZER_ITERATION"],
    },
    "ceres_minimizer_progress_to_stdout": {
        "type": "categorical",
        "choices": [True, False],
    },
    "ceres_check_gradients": {"type": "categorical", "choices": [True, False]},
    "ceres_gradient_check_relative_precision": {
        "type": "float",
        "low": 1e-12,
        "high": 1e-2,
        "log": True,
    },
    "ceres_gradient_check_numeric_derivative_relative_step_size": {
        "type": "float",
        "low": 1e-12,
        "high": 1e-2,
        "log": True,
    },
    "ceres_trust_region_problem_dump_iterations": {
        "type": "categorical",
        "choices": ["", "0", "0,5", "0,5,10"],
    },
    "ceres_trust_region_problem_dump_directory": {
        "type": "categorical",
        "choices": ["/tmp", "./outputs/ceres_dumps"],
    },
    "ceres_trust_region_problem_dump_format_type": {
        "type": "categorical",
        "choices": ["TEXTFILE", "CONSOLE"],
    },
}
