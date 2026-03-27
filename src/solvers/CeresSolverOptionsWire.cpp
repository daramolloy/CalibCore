/**
 * @file CeresSolverOptionsWire.cpp
 * @brief Maps @ref calib::core::CeresOptimizerSettings to @c ceres::Solver::Options.
 */
#include "calib/solvers/CeresSolverOptionsWire.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <ceres/types.h>

#include "calib/core/Logging.hpp"

namespace calib::solvers {
namespace {

void trimInPlace(std::string &s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.erase(s.begin());
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.pop_back();
    }
}

void parseCommaSeparatedInts(const std::string &raw, std::vector<int> &dst) {
    dst.clear();
    if (raw.empty()) {
        return;
    }
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, ',')) {
        trimInPlace(item);
        if (item.empty()) {
            continue;
        }
        try {
            dst.push_back(std::stoi(item));
        } catch (...) {
            calib::core::log(calib::core::LogLevel::Warn,
                             "solver.ceres: ignoring invalid trust region dump iteration '" + item +
                                 "'");
        }
    }
}

template <typename Enum>
void parseEnum(const std::string &value, bool (*strTo)(std::string, Enum *), Enum &out,
               const char *label, Enum fallback) {
    if (!strTo(value, &out)) {
        calib::core::log(calib::core::LogLevel::Warn, std::string("solver.ceres: unknown ") +
                                                          label + " '" + value +
                                                          "', using default");
        out = fallback;
    }
}

} // namespace

void wireCeresSolverOptions(const calib::core::SolverOptions &opt, ceres::Solver::Options &out) {
    const calib::core::CeresOptimizerSettings &c = opt.ceres;

    out.max_num_iterations = opt.maxIterations;
    out.function_tolerance = c.functionTolerance;
    out.gradient_tolerance = c.gradientTolerance;
    out.parameter_tolerance = c.parameterTolerance;
    out.max_solver_time_in_seconds = c.maxSolverTimeInSeconds;

    int threads = c.numThreads;
    if (threads <= 0) {
        threads = static_cast<int>(std::thread::hardware_concurrency());
    }
    if (threads <= 0) {
        threads = 1;
    }
    out.num_threads = threads;

    ceres::MinimizerType minimizer = ceres::TRUST_REGION;
    parseEnum(c.minimizerType, ceres::StringToMinimizerType, minimizer, "ceres_minimizer_type",
              ceres::TRUST_REGION);
    out.minimizer_type = minimizer;

    ceres::LineSearchDirectionType lsd = ceres::LBFGS;
    parseEnum(c.lineSearchDirectionType, ceres::StringToLineSearchDirectionType, lsd,
              "ceres_line_search_direction_type", ceres::LBFGS);
    out.line_search_direction_type = lsd;

    ceres::LineSearchType lst = ceres::WOLFE;
    parseEnum(c.lineSearchType, ceres::StringToLineSearchType, lst, "ceres_line_search_type",
              ceres::WOLFE);
    out.line_search_type = lst;

    ceres::NonlinearConjugateGradientType nlcg = ceres::FLETCHER_REEVES;
    parseEnum(c.nonlinearConjugateGradientType, ceres::StringToNonlinearConjugateGradientType, nlcg,
              "ceres_nonlinear_conjugate_gradient_type", ceres::FLETCHER_REEVES);
    out.nonlinear_conjugate_gradient_type = nlcg;

    out.max_lbfgs_rank = c.maxLbfgsRank;
    out.use_approximate_eigenvalue_bfgs_scaling = c.useApproximateEigenvalueBfgsScaling;

    ceres::LineSearchInterpolationType lsi = ceres::CUBIC;
    parseEnum(c.lineSearchInterpolationType, ceres::StringToLineSearchInterpolationType, lsi,
              "ceres_line_search_interpolation_type", ceres::CUBIC);
    out.line_search_interpolation_type = lsi;

    out.min_line_search_step_size = c.minLineSearchStepSize;
    out.line_search_sufficient_function_decrease = c.lineSearchSufficientFunctionDecrease;
    out.max_line_search_step_contraction = c.maxLineSearchStepContraction;
    out.min_line_search_step_contraction = c.minLineSearchStepContraction;
    out.max_num_line_search_step_size_iterations = c.maxNumLineSearchStepSizeIterations;
    out.max_num_line_search_direction_restarts = c.maxNumLineSearchDirectionRestarts;
    out.line_search_sufficient_curvature_decrease = c.lineSearchSufficientCurvatureDecrease;
    out.max_line_search_step_expansion = c.maxLineSearchStepExpansion;

    ceres::TrustRegionStrategyType trst = ceres::LEVENBERG_MARQUARDT;
    parseEnum(c.trustRegionStrategyType, ceres::StringToTrustRegionStrategyType, trst,
              "ceres_trust_region_strategy_type", ceres::LEVENBERG_MARQUARDT);
    out.trust_region_strategy_type = trst;

    ceres::DoglegType dog = ceres::TRADITIONAL_DOGLEG;
    parseEnum(c.doglegType, ceres::StringToDoglegType, dog, "ceres_dogleg_type",
              ceres::TRADITIONAL_DOGLEG);
    out.dogleg_type = dog;

    out.use_nonmonotonic_steps = c.useNonmonotonicSteps;
    out.max_consecutive_nonmonotonic_steps = c.maxConsecutiveNonmonotonicSteps;

    out.initial_trust_region_radius = c.initialTrustRegionRadius;
    out.max_trust_region_radius = c.maxTrustRegionRadius;
    out.min_trust_region_radius = c.minTrustRegionRadius;
    out.min_relative_decrease = c.minRelativeDecrease;
    out.min_lm_diagonal = c.minLmDiagonal;
    out.max_lm_diagonal = c.maxLmDiagonal;
    out.max_num_consecutive_invalid_steps = c.maxNumConsecutiveInvalidSteps;

    ceres::LinearSolverType linear = ceres::DENSE_SCHUR;
    parseEnum(c.linearSolverType, ceres::StringToLinearSolverType, linear,
              "ceres_linear_solver_type", ceres::DENSE_SCHUR);
    out.linear_solver_type = linear;

    ceres::PreconditionerType pre = ceres::JACOBI;
    parseEnum(c.preconditionerType, ceres::StringToPreconditionerType, pre,
              "ceres_preconditioner_type", ceres::JACOBI);
    out.preconditioner_type = pre;

    ceres::VisibilityClusteringType vis = ceres::CANONICAL_VIEWS;
    parseEnum(c.visibilityClusteringType, ceres::StringToVisibilityClusteringType, vis,
              "ceres_visibility_clustering_type", ceres::CANONICAL_VIEWS);
    out.visibility_clustering_type = vis;

    if (!c.denseLinearAlgebraLibraryType.empty()) {
        ceres::DenseLinearAlgebraLibraryType dlat = ceres::EIGEN;
        if (ceres::StringToDenseLinearAlgebraLibraryType(c.denseLinearAlgebraLibraryType, &dlat)) {
            out.dense_linear_algebra_library_type = dlat;
        } else {
            calib::core::log(calib::core::LogLevel::Warn,
                             "solver.ceres: unknown ceres_dense_linear_algebra_library_type '" +
                                 c.denseLinearAlgebraLibraryType + "'");
        }
    }
    if (!c.sparseLinearAlgebraLibraryType.empty()) {
        ceres::SparseLinearAlgebraLibraryType slat = ceres::SUITE_SPARSE;
        if (ceres::StringToSparseLinearAlgebraLibraryType(c.sparseLinearAlgebraLibraryType,
                                                          &slat)) {
            out.sparse_linear_algebra_library_type = slat;
        } else {
            calib::core::log(calib::core::LogLevel::Warn,
                             "solver.ceres: unknown ceres_sparse_linear_algebra_library_type '" +
                                 c.sparseLinearAlgebraLibraryType + "'");
        }
    }

    ceres::LinearSolverOrderingType ord = ceres::AMD;
    parseEnum(c.linearSolverOrderingType, ceres::StringToLinearSolverOrderingType, ord,
              "ceres_linear_solver_ordering_type", ceres::AMD);
    out.linear_solver_ordering_type = ord;

    out.use_explicit_schur_complement = c.useExplicitSchurComplement;
    out.dynamic_sparsity = c.dynamicSparsity;
    out.use_mixed_precision_solves = c.useMixedPrecisionSolves;
    out.max_num_refinement_iterations = c.maxNumRefinementIterations;
    out.min_linear_solver_iterations = c.minLinearSolverIterations;
    out.max_linear_solver_iterations = c.maxLinearSolverIterations;
    out.max_num_spse_iterations = c.maxNumSpseIterations;
    out.use_spse_initialization = c.useSpseInitialization;
    out.spse_tolerance = c.spseTolerance;
    out.eta = c.eta;
    out.jacobi_scaling = c.jacobiScaling;
    out.use_inner_iterations = c.useInnerIterations;
    out.inner_iteration_tolerance = c.innerIterationTolerance;

    ceres::LoggingType logt = ceres::PER_MINIMIZER_ITERATION;
    if (!ceres::StringtoLoggingType(c.loggingType, &logt)) {
        calib::core::log(calib::core::LogLevel::Warn,
                         "solver.ceres: unknown ceres_logging_type '" + c.loggingType + "'");
        logt = ceres::PER_MINIMIZER_ITERATION;
    }
    out.logging_type = logt;

    out.minimizer_progress_to_stdout = c.minimizerProgressToStdout;
    out.check_gradients = c.checkGradients;
    out.gradient_check_relative_precision = c.gradientCheckRelativePrecision;
    out.gradient_check_numeric_derivative_relative_step_size =
        c.gradientCheckNumericDerivativeRelativeStepSize;

    parseCommaSeparatedInts(c.trustRegionProblemDumpIterations,
                            out.trust_region_minimizer_iterations_to_dump);
    out.trust_region_problem_dump_directory = c.trustRegionProblemDumpDirectory;
    ceres::DumpFormatType dmp = ceres::TEXTFILE;
    if (!ceres::StringtoDumpFormatType(c.trustRegionProblemDumpFormatType, &dmp)) {
        calib::core::log(calib::core::LogLevel::Warn,
                         "solver.ceres: unknown ceres_trust_region_problem_dump_format_type '" +
                             c.trustRegionProblemDumpFormatType + "'");
        dmp = ceres::TEXTFILE;
    }
    out.trust_region_problem_dump_format_type = dmp;
}

} // namespace calib::solvers
