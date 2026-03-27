/**
 * @file CalibrationRunConfig.cpp
 * @brief Load/write hierarchical calibration run configuration (see @ref
 * calib::core::CalibrationRunConfig).
 */
#include "calib/core/CalibrationRunConfig.hpp"

#include <exception>
#include <filesystem>

#include <opencv2/core/persistence.hpp>

namespace calib::core {
namespace {

void readString(const cv::FileNode &node, const char *key, std::string &dst) {
    const auto n = node[key];
    if (!n.empty()) {
        std::string s = static_cast<std::string>(n);
        if (!s.empty()) {
            dst = std::move(s);
        }
    }
}

void readInt(const cv::FileNode &node, const char *key, int &dst) {
    const auto n = node[key];
    if (!n.empty()) {
        dst = static_cast<int>(n);
    }
}

void readFloat(const cv::FileNode &node, const char *key, float &dst) {
    const auto n = node[key];
    if (!n.empty()) {
        dst = static_cast<float>(n.real());
    }
}

void readDouble(const cv::FileNode &node, const char *key, double &dst) {
    const auto n = node[key];
    if (!n.empty()) {
        dst = static_cast<double>(n.real());
    }
}

void readBool(const cv::FileNode &node, const char *key, bool &dst) {
    const auto n = node[key];
    if (!n.empty()) {
        dst = static_cast<int>(n) != 0;
    }
}

void readIntVector(const cv::FileNode &node, const char *key, std::vector<int> &dst) {
    const cv::FileNode seq = node[key];
    // Important for compare-all defaults:
    // when a key is *missing*, OpenCV may still return a FileNode that reports `isSeq()`
    // but contains no elements. Clearing `dst` in that case wipes the defaults, which
    // prevents compare-all from producing any term-count variants.
    //
    // We only override when the sequence is both a sequence and the key is present.
    // If the YAML key is missing, OpenCV may still present a "Seq but empty" node;
    // treating that as "present" would wipe the default compare-all term sweeps.
    // Using `isNone()` lets callers explicitly set `[]` to clear the list, while
    // still preserving defaults when the key is absent.
    if (!seq.isSeq() || seq.isNone()) {
        return;
    }
    dst.clear();
    for (const auto &item : seq) {
        dst.push_back(static_cast<int>(item));
    }
}

void readCompareAll(const cv::FileNode &node, CalibrationRunConfig &cfg) {
    if (!node.isMap()) {
        return;
    }
    readIntVector(node, "radial_poly_forward_terms", cfg.compareAll.radialPolyForwardTerms);
    readIntVector(node, "opencv_fisheye_forward_terms", cfg.compareAll.opencvFisheyeForwardTerms);
    readIntVector(node, "pinhole_radial_symmetric_forward_terms",
                  cfg.compareAll.pinholeRadialSymmetricForwardTerms);
    readIntVector(node, "kannala_brandt_fisheye_forward_terms",
                  cfg.compareAll.kannalaBrandtFisheyeForwardTerms);
    readIntVector(node, "brown_conrady_thin_prism_forward_terms",
                  cfg.compareAll.brownConradyThinPrismForwardTerms);
}

void readLegacyFlatRoot(const cv::FileNode &root, CalibrationRunConfig &cfg) {
    readString(root, "mode", cfg.mode);
    readString(root, "images_dir", cfg.imagesDir);
    readString(root, "image_input", cfg.imageInputKind);
    readString(root, "target_config", cfg.targetConfigPath);
    readString(root, "reference_calibration_json", cfg.referenceCalibrationJsonPath);
    readString(root, "target", cfg.targetId);
    readString(root, "camera_model", cfg.cameraModelId);
    readString(root, "solver", cfg.solverId);
    readString(root, "eeprom_layout", cfg.eepromLayoutId);
    readString(root, "log_level", cfg.pipeline.logLevel);
    readString(root, "decoded_frame_cache_dir", cfg.pipeline.decodedFrameCacheDir);
    readInt(root, "rows", cfg.planar.rows);
    readInt(root, "cols", cfg.planar.cols);
    readInt(root, "max_iterations", cfg.solver.maxIterations);
    readInt(root, "detection_timeout_ms", cfg.pipeline.detectionTimeoutMs);
    readInt(root, "detect_workers", cfg.pipeline.detectWorkers);
    readFloat(root, "square_size", cfg.planar.squareSizeMeters);
    readDouble(root, "robust_loss_scale", cfg.solver.robustLossScale);
    readDouble(root, "min_focal", cfg.solver.minFocal);
    readDouble(root, "max_focal", cfg.solver.maxFocal);
    readDouble(root, "max_abs_skew", cfg.solver.maxAbsSkew);
    readDouble(root, "max_abs_distortion", cfg.solver.maxAbsDistortionCoeff);
    readDouble(root, "outlier_percentile", cfg.solver.outlierPercentile);
    readDouble(root, "outlier_threshold_floor_px", cfg.solver.outlierThresholdFloorPx);
    readBool(root, "fix_intrinsics_and_distortion", cfg.solver.fixIntrinsicsAndDistortion);
    readBool(root, "compute_intrinsic_covariance", cfg.solver.computeIntrinsicCovariance);
    readBool(root, "frame_outlier_rejection", cfg.solver.enableFrameOutlierRejection);
    readInt(root, "frame_outlier_max_passes", cfg.solver.frameOutlierMaxPasses);
    readDouble(root, "frame_outlier_rms_median_multiplier",
               cfg.solver.frameOutlierRmsMedianMultiplier);
    readDouble(root, "frame_outlier_min_absolute_rms_px", cfg.solver.frameOutlierMinAbsoluteRmsPx);
    {
        int minRem = static_cast<int>(cfg.solver.frameOutlierMinRemainingFrames);
        readInt(root, "frame_outlier_min_remaining_frames", minRem);
        if (minRem >= 1) {
            cfg.solver.frameOutlierMinRemainingFrames = static_cast<std::size_t>(minRem);
        }
    }
    readString(root, "ceres_linear_solver_type", cfg.solver.ceres.linearSolverType);
    readString(root, "ceres_trust_region_strategy_type", cfg.solver.ceres.trustRegionStrategyType);
    readString(root, "ceres_minimizer_type", cfg.solver.ceres.minimizerType);
    readString(root, "ceres_line_search_direction_type", cfg.solver.ceres.lineSearchDirectionType);
    readString(root, "ceres_line_search_type", cfg.solver.ceres.lineSearchType);
    readString(root, "ceres_nonlinear_conjugate_gradient_type",
               cfg.solver.ceres.nonlinearConjugateGradientType);
    readInt(root, "ceres_max_lbfgs_rank", cfg.solver.ceres.maxLbfgsRank);
    readBool(root, "ceres_use_approximate_eigenvalue_bfgs_scaling",
             cfg.solver.ceres.useApproximateEigenvalueBfgsScaling);
    readString(root, "ceres_line_search_interpolation_type",
               cfg.solver.ceres.lineSearchInterpolationType);
    readDouble(root, "ceres_min_line_search_step_size", cfg.solver.ceres.minLineSearchStepSize);
    readDouble(root, "ceres_line_search_sufficient_function_decrease",
               cfg.solver.ceres.lineSearchSufficientFunctionDecrease);
    readDouble(root, "ceres_max_line_search_step_contraction",
               cfg.solver.ceres.maxLineSearchStepContraction);
    readDouble(root, "ceres_min_line_search_step_contraction",
               cfg.solver.ceres.minLineSearchStepContraction);
    readInt(root, "ceres_max_num_line_search_step_size_iterations",
            cfg.solver.ceres.maxNumLineSearchStepSizeIterations);
    readInt(root, "ceres_max_num_line_search_direction_restarts",
            cfg.solver.ceres.maxNumLineSearchDirectionRestarts);
    readDouble(root, "ceres_line_search_sufficient_curvature_decrease",
               cfg.solver.ceres.lineSearchSufficientCurvatureDecrease);
    readDouble(root, "ceres_max_line_search_step_expansion",
               cfg.solver.ceres.maxLineSearchStepExpansion);
    readString(root, "ceres_dogleg_type", cfg.solver.ceres.doglegType);
    readBool(root, "ceres_use_nonmonotonic_steps", cfg.solver.ceres.useNonmonotonicSteps);
    readInt(root, "ceres_max_consecutive_nonmonotonic_steps",
            cfg.solver.ceres.maxConsecutiveNonmonotonicSteps);
    readDouble(root, "ceres_max_solver_time_in_seconds", cfg.solver.ceres.maxSolverTimeInSeconds);
    readInt(root, "ceres_num_threads", cfg.solver.ceres.numThreads);
    readDouble(root, "ceres_function_tolerance", cfg.solver.ceres.functionTolerance);
    readDouble(root, "ceres_gradient_tolerance", cfg.solver.ceres.gradientTolerance);
    readDouble(root, "ceres_parameter_tolerance", cfg.solver.ceres.parameterTolerance);
    readDouble(root, "ceres_initial_trust_region_radius",
               cfg.solver.ceres.initialTrustRegionRadius);
    readDouble(root, "ceres_max_trust_region_radius", cfg.solver.ceres.maxTrustRegionRadius);
    readDouble(root, "ceres_min_trust_region_radius", cfg.solver.ceres.minTrustRegionRadius);
    readDouble(root, "ceres_min_relative_decrease", cfg.solver.ceres.minRelativeDecrease);
    readDouble(root, "ceres_min_lm_diagonal", cfg.solver.ceres.minLmDiagonal);
    readDouble(root, "ceres_max_lm_diagonal", cfg.solver.ceres.maxLmDiagonal);
    readInt(root, "ceres_max_num_consecutive_invalid_steps",
            cfg.solver.ceres.maxNumConsecutiveInvalidSteps);
    readString(root, "ceres_preconditioner_type", cfg.solver.ceres.preconditionerType);
    readString(root, "ceres_visibility_clustering_type", cfg.solver.ceres.visibilityClusteringType);
    readString(root, "ceres_dense_linear_algebra_library_type",
               cfg.solver.ceres.denseLinearAlgebraLibraryType);
    readString(root, "ceres_sparse_linear_algebra_library_type",
               cfg.solver.ceres.sparseLinearAlgebraLibraryType);
    readString(root, "ceres_linear_solver_ordering_type",
               cfg.solver.ceres.linearSolverOrderingType);
    readBool(root, "ceres_use_explicit_schur_complement",
             cfg.solver.ceres.useExplicitSchurComplement);
    readBool(root, "ceres_dynamic_sparsity", cfg.solver.ceres.dynamicSparsity);
    readBool(root, "ceres_use_mixed_precision_solves", cfg.solver.ceres.useMixedPrecisionSolves);
    readInt(root, "ceres_max_num_refinement_iterations",
            cfg.solver.ceres.maxNumRefinementIterations);
    readInt(root, "ceres_min_linear_solver_iterations", cfg.solver.ceres.minLinearSolverIterations);
    readInt(root, "ceres_max_linear_solver_iterations", cfg.solver.ceres.maxLinearSolverIterations);
    readInt(root, "ceres_max_num_spse_iterations", cfg.solver.ceres.maxNumSpseIterations);
    readBool(root, "ceres_use_spse_initialization", cfg.solver.ceres.useSpseInitialization);
    readDouble(root, "ceres_spse_tolerance", cfg.solver.ceres.spseTolerance);
    readDouble(root, "ceres_eta", cfg.solver.ceres.eta);
    readBool(root, "ceres_jacobi_scaling", cfg.solver.ceres.jacobiScaling);
    readBool(root, "ceres_use_inner_iterations", cfg.solver.ceres.useInnerIterations);
    readDouble(root, "ceres_inner_iteration_tolerance", cfg.solver.ceres.innerIterationTolerance);
    readString(root, "ceres_logging_type", cfg.solver.ceres.loggingType);
    readBool(root, "ceres_minimizer_progress_to_stdout",
             cfg.solver.ceres.minimizerProgressToStdout);
    readBool(root, "ceres_check_gradients", cfg.solver.ceres.checkGradients);
    readDouble(root, "ceres_gradient_check_relative_precision",
               cfg.solver.ceres.gradientCheckRelativePrecision);
    readDouble(root, "ceres_gradient_check_numeric_derivative_relative_step_size",
               cfg.solver.ceres.gradientCheckNumericDerivativeRelativeStepSize);
    readString(root, "ceres_trust_region_problem_dump_iterations",
               cfg.solver.ceres.trustRegionProblemDumpIterations);
    readString(root, "ceres_trust_region_problem_dump_directory",
               cfg.solver.ceres.trustRegionProblemDumpDirectory);
    readString(root, "ceres_trust_region_problem_dump_format_type",
               cfg.solver.ceres.trustRegionProblemDumpFormatType);
    readBool(root, "debug", cfg.pipeline.debug);
    readBool(root, "robust_loss", cfg.solver.useRobustLoss);
    readBool(root, "parallel_detections", cfg.pipeline.parallelDetections);
    readBool(root, "cache_decoded_frames", cfg.pipeline.cacheDecodedFrames);
    readDouble(root, "min_convex_hull_image_area_ratio", cfg.pipeline.minConvexHullImageAreaRatio);
    readBool(root, "outlier_rejection", cfg.solver.enableOutlierRejection);
}

void readModules(const cv::FileNode &mods, CalibrationRunConfig &cfg) {
    if (!mods.isMap()) {
        return;
    }
    readString(mods, "target", cfg.targetId);
    readString(mods, "camera_model", cfg.cameraModelId);
    readString(mods, "solver", cfg.solverId);
    readString(mods, "eeprom_layout", cfg.eepromLayoutId);
}

void readPaths(const cv::FileNode &paths, CalibrationRunConfig &cfg) {
    if (!paths.isMap()) {
        return;
    }
    readString(paths, "images_dir", cfg.imagesDir);
    readString(paths, "image_input", cfg.imageInputKind);
    readString(paths, "target_config", cfg.targetConfigPath);
    readString(paths, "reference_calibration_json", cfg.referenceCalibrationJsonPath);
}

void readTargetGeometry(const cv::FileNode &tg, CalibrationRunConfig &cfg) {
    if (!tg.isMap()) {
        return;
    }
    // Legacy flat keys under target_geometry (planar).
    readInt(tg, "rows", cfg.planar.rows);
    readInt(tg, "cols", cfg.planar.cols);
    readFloat(tg, "square_size", cfg.planar.squareSizeMeters);
    readFloat(tg, "square_size_m", cfg.planar.squareSizeMeters);
    const cv::FileNode planarNode = tg["planar"];
    if (planarNode.isMap()) {
        readInt(planarNode, "rows", cfg.planar.rows);
        readInt(planarNode, "cols", cfg.planar.cols);
        readFloat(planarNode, "square_size", cfg.planar.squareSizeMeters);
        readFloat(planarNode, "square_size_m", cfg.planar.squareSizeMeters);
    }
    const cv::FileNode doeNode = tg["doe"];
    if (doeNode.isMap()) {
        readFloat(doeNode, "lambda_um", cfg.doe.wavelengthUm);
        readFloat(doeNode, "period_x_um", cfg.doe.periodXUm);
        readFloat(doeNode, "period_y_um", cfg.doe.periodYUm);
    }
}

void readSolver(const cv::FileNode &sol, CalibrationRunConfig &cfg) {
    if (!sol.isMap()) {
        return;
    }
    readInt(sol, "max_iterations", cfg.solver.maxIterations);
    readBool(sol, "robust_loss", cfg.solver.useRobustLoss);
    readDouble(sol, "robust_loss_scale", cfg.solver.robustLossScale);
    readDouble(sol, "min_focal", cfg.solver.minFocal);
    readDouble(sol, "max_focal", cfg.solver.maxFocal);
    readDouble(sol, "max_abs_skew", cfg.solver.maxAbsSkew);
    readDouble(sol, "max_abs_distortion", cfg.solver.maxAbsDistortionCoeff);
    readBool(sol, "outlier_rejection", cfg.solver.enableOutlierRejection);
    readDouble(sol, "outlier_percentile", cfg.solver.outlierPercentile);
    readDouble(sol, "outlier_threshold_floor_px", cfg.solver.outlierThresholdFloorPx);
    readBool(sol, "fix_intrinsics_and_distortion", cfg.solver.fixIntrinsicsAndDistortion);
    readBool(sol, "compute_intrinsic_covariance", cfg.solver.computeIntrinsicCovariance);
    readBool(sol, "frame_outlier_rejection", cfg.solver.enableFrameOutlierRejection);
    readInt(sol, "frame_outlier_max_passes", cfg.solver.frameOutlierMaxPasses);
    readDouble(sol, "frame_outlier_rms_median_multiplier",
               cfg.solver.frameOutlierRmsMedianMultiplier);
    readDouble(sol, "frame_outlier_min_absolute_rms_px", cfg.solver.frameOutlierMinAbsoluteRmsPx);
    {
        int minRem = static_cast<int>(cfg.solver.frameOutlierMinRemainingFrames);
        readInt(sol, "frame_outlier_min_remaining_frames", minRem);
        if (minRem >= 1) {
            cfg.solver.frameOutlierMinRemainingFrames = static_cast<std::size_t>(minRem);
        }
    }
    readString(sol, "ceres_linear_solver_type", cfg.solver.ceres.linearSolverType);
    readString(sol, "ceres_trust_region_strategy_type", cfg.solver.ceres.trustRegionStrategyType);
    readString(sol, "ceres_minimizer_type", cfg.solver.ceres.minimizerType);
    readString(sol, "ceres_line_search_direction_type", cfg.solver.ceres.lineSearchDirectionType);
    readString(sol, "ceres_line_search_type", cfg.solver.ceres.lineSearchType);
    readString(sol, "ceres_nonlinear_conjugate_gradient_type",
               cfg.solver.ceres.nonlinearConjugateGradientType);
    readInt(sol, "ceres_max_lbfgs_rank", cfg.solver.ceres.maxLbfgsRank);
    readBool(sol, "ceres_use_approximate_eigenvalue_bfgs_scaling",
             cfg.solver.ceres.useApproximateEigenvalueBfgsScaling);
    readString(sol, "ceres_line_search_interpolation_type",
               cfg.solver.ceres.lineSearchInterpolationType);
    readDouble(sol, "ceres_min_line_search_step_size", cfg.solver.ceres.minLineSearchStepSize);
    readDouble(sol, "ceres_line_search_sufficient_function_decrease",
               cfg.solver.ceres.lineSearchSufficientFunctionDecrease);
    readDouble(sol, "ceres_max_line_search_step_contraction",
               cfg.solver.ceres.maxLineSearchStepContraction);
    readDouble(sol, "ceres_min_line_search_step_contraction",
               cfg.solver.ceres.minLineSearchStepContraction);
    readInt(sol, "ceres_max_num_line_search_step_size_iterations",
            cfg.solver.ceres.maxNumLineSearchStepSizeIterations);
    readInt(sol, "ceres_max_num_line_search_direction_restarts",
            cfg.solver.ceres.maxNumLineSearchDirectionRestarts);
    readDouble(sol, "ceres_line_search_sufficient_curvature_decrease",
               cfg.solver.ceres.lineSearchSufficientCurvatureDecrease);
    readDouble(sol, "ceres_max_line_search_step_expansion",
               cfg.solver.ceres.maxLineSearchStepExpansion);
    readString(sol, "ceres_dogleg_type", cfg.solver.ceres.doglegType);
    readBool(sol, "ceres_use_nonmonotonic_steps", cfg.solver.ceres.useNonmonotonicSteps);
    readInt(sol, "ceres_max_consecutive_nonmonotonic_steps",
            cfg.solver.ceres.maxConsecutiveNonmonotonicSteps);
    readDouble(sol, "ceres_max_solver_time_in_seconds", cfg.solver.ceres.maxSolverTimeInSeconds);
    readInt(sol, "ceres_num_threads", cfg.solver.ceres.numThreads);
    readDouble(sol, "ceres_function_tolerance", cfg.solver.ceres.functionTolerance);
    readDouble(sol, "ceres_gradient_tolerance", cfg.solver.ceres.gradientTolerance);
    readDouble(sol, "ceres_parameter_tolerance", cfg.solver.ceres.parameterTolerance);
    readDouble(sol, "ceres_initial_trust_region_radius", cfg.solver.ceres.initialTrustRegionRadius);
    readDouble(sol, "ceres_max_trust_region_radius", cfg.solver.ceres.maxTrustRegionRadius);
    readDouble(sol, "ceres_min_trust_region_radius", cfg.solver.ceres.minTrustRegionRadius);
    readDouble(sol, "ceres_min_relative_decrease", cfg.solver.ceres.minRelativeDecrease);
    readDouble(sol, "ceres_min_lm_diagonal", cfg.solver.ceres.minLmDiagonal);
    readDouble(sol, "ceres_max_lm_diagonal", cfg.solver.ceres.maxLmDiagonal);
    readInt(sol, "ceres_max_num_consecutive_invalid_steps",
            cfg.solver.ceres.maxNumConsecutiveInvalidSteps);
    readString(sol, "ceres_preconditioner_type", cfg.solver.ceres.preconditionerType);
    readString(sol, "ceres_visibility_clustering_type", cfg.solver.ceres.visibilityClusteringType);
    readString(sol, "ceres_dense_linear_algebra_library_type",
               cfg.solver.ceres.denseLinearAlgebraLibraryType);
    readString(sol, "ceres_sparse_linear_algebra_library_type",
               cfg.solver.ceres.sparseLinearAlgebraLibraryType);
    readString(sol, "ceres_linear_solver_ordering_type", cfg.solver.ceres.linearSolverOrderingType);
    readBool(sol, "ceres_use_explicit_schur_complement",
             cfg.solver.ceres.useExplicitSchurComplement);
    readBool(sol, "ceres_dynamic_sparsity", cfg.solver.ceres.dynamicSparsity);
    readBool(sol, "ceres_use_mixed_precision_solves", cfg.solver.ceres.useMixedPrecisionSolves);
    readInt(sol, "ceres_max_num_refinement_iterations",
            cfg.solver.ceres.maxNumRefinementIterations);
    readInt(sol, "ceres_min_linear_solver_iterations", cfg.solver.ceres.minLinearSolverIterations);
    readInt(sol, "ceres_max_linear_solver_iterations", cfg.solver.ceres.maxLinearSolverIterations);
    readInt(sol, "ceres_max_num_spse_iterations", cfg.solver.ceres.maxNumSpseIterations);
    readBool(sol, "ceres_use_spse_initialization", cfg.solver.ceres.useSpseInitialization);
    readDouble(sol, "ceres_spse_tolerance", cfg.solver.ceres.spseTolerance);
    readDouble(sol, "ceres_eta", cfg.solver.ceres.eta);
    readBool(sol, "ceres_jacobi_scaling", cfg.solver.ceres.jacobiScaling);
    readBool(sol, "ceres_use_inner_iterations", cfg.solver.ceres.useInnerIterations);
    readDouble(sol, "ceres_inner_iteration_tolerance", cfg.solver.ceres.innerIterationTolerance);
    readString(sol, "ceres_logging_type", cfg.solver.ceres.loggingType);
    readBool(sol, "ceres_minimizer_progress_to_stdout", cfg.solver.ceres.minimizerProgressToStdout);
    readBool(sol, "ceres_check_gradients", cfg.solver.ceres.checkGradients);
    readDouble(sol, "ceres_gradient_check_relative_precision",
               cfg.solver.ceres.gradientCheckRelativePrecision);
    readDouble(sol, "ceres_gradient_check_numeric_derivative_relative_step_size",
               cfg.solver.ceres.gradientCheckNumericDerivativeRelativeStepSize);
    readString(sol, "ceres_trust_region_problem_dump_iterations",
               cfg.solver.ceres.trustRegionProblemDumpIterations);
    readString(sol, "ceres_trust_region_problem_dump_directory",
               cfg.solver.ceres.trustRegionProblemDumpDirectory);
    readString(sol, "ceres_trust_region_problem_dump_format_type",
               cfg.solver.ceres.trustRegionProblemDumpFormatType);
}

void readFrameQualitySettings(const cv::FileNode &fq, CalibrationRunConfig &cfg) {
    if (!fq.isMap()) {
        return;
    }
    readDouble(fq, "min_laplacian_variance", cfg.pipeline.frameQuality.minLaplacianVariance);
    readDouble(fq, "min_mean_luma", cfg.pipeline.frameQuality.minMeanLuma);
    readDouble(fq, "max_mean_luma", cfg.pipeline.frameQuality.maxMeanLuma);
    readBool(fq, "clahe_enabled", cfg.pipeline.frameQuality.claheEnabled);
    readDouble(fq, "clahe_clip_limit", cfg.pipeline.frameQuality.claheClipLimit);
    readInt(fq, "clahe_tile_size", cfg.pipeline.frameQuality.claheTileSize);
}

void readCheckerboardPipelineSettings(const cv::FileNode &cb, CalibrationRunConfig &cfg) {
    if (!cb.isMap()) {
        return;
    }
    readDouble(cb, "max_quad_angle_deviation_deg",
               cfg.pipeline.checkerboard.maxQuadAngleDeviationDeg);
    readDouble(cb, "max_side_length_ratio", cfg.pipeline.checkerboard.maxSideLengthRatio);
    readDouble(cb, "max_homography_rms_px", cfg.pipeline.checkerboard.maxHomographyRmsPx);
}

void readPipeline(const cv::FileNode &pl, CalibrationRunConfig &cfg) {
    if (!pl.isMap()) {
        return;
    }
    readString(pl, "log_level", cfg.pipeline.logLevel);
    readBool(pl, "debug", cfg.pipeline.debug);
    readInt(pl, "detection_timeout_ms", cfg.pipeline.detectionTimeoutMs);
    readBool(pl, "parallel_detections", cfg.pipeline.parallelDetections);
    readInt(pl, "detect_workers", cfg.pipeline.detectWorkers);
    readBool(pl, "cache_decoded_frames", cfg.pipeline.cacheDecodedFrames);
    readString(pl, "decoded_frame_cache_dir", cfg.pipeline.decodedFrameCacheDir);
    readDouble(pl, "min_convex_hull_image_area_ratio", cfg.pipeline.minConvexHullImageAreaRatio);
    readFrameQualitySettings(pl["frame_quality"], cfg);
    readCheckerboardPipelineSettings(pl["checkerboard"], cfg);
}

void readNestedOverrides(const cv::FileNode &root, CalibrationRunConfig &cfg) {
    readInt(root, "config_version", cfg.configVersion);
    readModules(root["modules"], cfg);
    readPaths(root["paths"], cfg);
    readTargetGeometry(root["target_geometry"], cfg);
    readSolver(root["solver"], cfg);
    readPipeline(root["pipeline"], cfg);
    readCompareAll(root["compare_all"], cfg);
    // mode at top level in nested style
    readString(root, "mode", cfg.mode);
    readString(root, "images_dir", cfg.imagesDir);
    readString(root, "image_input", cfg.imageInputKind);
    readString(root, "target_config", cfg.targetConfigPath);
    readString(root, "reference_calibration_json", cfg.referenceCalibrationJsonPath);
}

} // namespace

CalibrationRunConfig makeDefaultCalibrationRunConfig() {
    CalibrationRunConfig cfg{};
    cfg.solver.maxIterations = 500;
    cfg.solver.useRobustLoss = true;
    cfg.solver.robustLossScale = 1.0;
    cfg.solver.minFocal = 1.0;
    cfg.solver.maxFocal = 100000.0;
    cfg.solver.maxAbsSkew = 200.0;
    cfg.solver.maxAbsDistortionCoeff = 2.0;
    cfg.solver.enableOutlierRejection = true;
    cfg.solver.outlierPercentile = 0.90;
    cfg.solver.outlierThresholdFloorPx = 2.5;
    // Compare-all defaults: sweep a small set of plausible polynomial term counts
    // for coefficient-flexible models (ranked later by MAE in compare-all mode).
    cfg.compareAll.radialPolyForwardTerms = {4, 5, 7};
    cfg.compareAll.opencvFisheyeForwardTerms = {2, 3, 4};
    cfg.compareAll.pinholeRadialSymmetricForwardTerms = {2, 3, 4, 5};
    cfg.compareAll.kannalaBrandtFisheyeForwardTerms = {2, 3, 4};
    cfg.compareAll.brownConradyThinPrismForwardTerms = {5, 7, 9};
    // cfg.solver.ceres: defaults from @ref CeresOptimizerSettings in Types.hpp
    return cfg;
}

bool loadCalibrationRunConfigFromFile(const std::string &path, CalibrationRunConfig &out,
                                      std::string *errorMessage) {
    cv::FileStorage fs{};
    try {
        fs.open(path, cv::FileStorage::READ);
    } catch (const std::exception &ex) {
        if (errorMessage != nullptr) {
            *errorMessage = ex.what();
        }
        return false;
    } catch (...) {
        if (errorMessage != nullptr) {
            *errorMessage = "failed to open or parse";
        }
        return false;
    }
    if (!fs.isOpened()) {
        if (errorMessage != nullptr) {
            *errorMessage = "failed to open or parse";
        }
        return false;
    }
    out = makeDefaultCalibrationRunConfig();
    const cv::FileNode root = fs.root();
    // Legacy experiment files: flat keys only
    readLegacyFlatRoot(root, out);
    // Nested canonical layout (overrides flat where maps exist)
    readNestedOverrides(root, out);
    out.loadedFromPath = path;
    return true;
}

void writeDefaultCalibrationRunConfigYaml(std::ostream &os) {
    const CalibrationRunConfig d = makeDefaultCalibrationRunConfig();
    os << "%YAML:1.0\n"
          "---\n"
          "# CalibCore: default run configuration (OpenCV FileStorage YAML).\n"
          "# Run: CalibCore --config this_file.yaml --image <path>\n"
          "\n"
          "config_version: "
       << d.configVersion
       << "\n"
          "# mode: single | compare-all | validate-intrinsics\n"
          "mode: single\n"
          "\n"
          "# --- Optional nested layout (recommended for new projects) ----------------\n"
          "\n"
          "modules:\n"
          "  target: "
       << d.targetId
       << "\n"
          "  camera_model: "
       << d.cameraModelId
       << "\n"
          "  solver: "
       << d.solverId
       << "\n"
          "  eeprom_layout: "
       << d.eepromLayoutId
       << "\n"
          "\n"
          "paths:\n"
          "  # image_input: directory | file — how --image is interpreted; empty = auto (doe→file, "
          "else directory)\n"
          "  image_input: \"\"\n"
          "  # images_dir: optional; --image overrides when using directory mode\n"
          "  images_dir: \"\"\n"
          "  # target_config: optional OpenCV YAML for target geometry\n"
          "  target_config: \"\"\n"
          "  # reference_calibration_json: prior outputs/calibration_result.json for "
          "validate-intrinsics\n"
          "  reference_calibration_json: \"\"\n"
          "\n"
          "target_geometry:\n"
          "  planar:\n"
          "    rows: "
       << d.planar.rows
       << "\n"
          "    cols: "
       << d.planar.cols
       << "\n"
          "    square_size: "
       << d.planar.squareSizeMeters
       << "\n"
          "  doe:\n"
          "    lambda_um: "
       << d.doe.wavelengthUm
       << "\n"
          "    period_x_um: "
       << d.doe.periodXUm
       << "\n"
          "    period_y_um: "
       << d.doe.periodYUm
       << "\n"
          "\n"
          "solver:\n"
          "  max_iterations: "
       << d.solver.maxIterations
       << "\n"
          "  robust_loss: "
       << (d.solver.useRobustLoss ? 1 : 0)
       << "\n"
          "  robust_loss_scale: "
       << d.solver.robustLossScale
       << "\n"
          "  min_focal: "
       << d.solver.minFocal
       << "\n"
          "  max_focal: "
       << d.solver.maxFocal
       << "\n"
          "  max_abs_skew: "
       << d.solver.maxAbsSkew
       << "\n"
          "  max_abs_distortion: "
       << d.solver.maxAbsDistortionCoeff
       << "\n"
          "  outlier_rejection: "
       << (d.solver.enableOutlierRejection ? 1 : 0)
       << "\n"
          "  outlier_percentile: "
       << d.solver.outlierPercentile
       << "\n"
          "  outlier_threshold_floor_px: "
       << d.solver.outlierThresholdFloorPx
       << "\n"
          "  # Optional: marginal std dev of intrinsics from Ceres covariance (see README)\n"
          "  compute_intrinsic_covariance: "
       << (d.solver.computeIntrinsicCovariance ? 1 : 0)
       << "\n"
          "  # whole-frame: drop views with high per-frame RMS, then re-optimize (non-DoE)\n"
          "  frame_outlier_rejection: "
       << (d.solver.enableFrameOutlierRejection ? 1 : 0)
       << "\n"
          "  frame_outlier_max_passes: "
       << d.solver.frameOutlierMaxPasses
       << "\n"
          "  frame_outlier_rms_median_multiplier: "
       << d.solver.frameOutlierRmsMedianMultiplier
       << "\n"
          "  frame_outlier_min_absolute_rms_px: "
       << d.solver.frameOutlierMinAbsoluteRmsPx
       << "\n"
          "  frame_outlier_min_remaining_frames: "
       << d.solver.frameOutlierMinRemainingFrames
       << "\n"
          "  # fix_intrinsics_and_distortion: 1 = optimize poses only (set automatically for "
          "validate-intrinsics)\n"
          "  fix_intrinsics_and_distortion: "
       << (d.solver.fixIntrinsicsAndDistortion ? 1 : 0)
       << "\n"
          "  # Ceres @c Solver::Options mirror (see docs/ceres_solver_options.md)\n"
          "  ceres_linear_solver_type: "
       << d.solver.ceres.linearSolverType
       << "\n"
          "  ceres_trust_region_strategy_type: "
       << d.solver.ceres.trustRegionStrategyType
       << "\n"
          "  ceres_minimizer_type: "
       << d.solver.ceres.minimizerType
       << "\n"
          "  ceres_line_search_direction_type: "
       << d.solver.ceres.lineSearchDirectionType
       << "\n"
          "  ceres_line_search_type: "
       << d.solver.ceres.lineSearchType
       << "\n"
          "  ceres_nonlinear_conjugate_gradient_type: "
       << d.solver.ceres.nonlinearConjugateGradientType
       << "\n"
          "  ceres_max_lbfgs_rank: "
       << d.solver.ceres.maxLbfgsRank
       << "\n"
          "  ceres_use_approximate_eigenvalue_bfgs_scaling: "
       << (d.solver.ceres.useApproximateEigenvalueBfgsScaling ? 1 : 0)
       << "\n"
          "  ceres_line_search_interpolation_type: "
       << d.solver.ceres.lineSearchInterpolationType
       << "\n"
          "  ceres_min_line_search_step_size: "
       << d.solver.ceres.minLineSearchStepSize
       << "\n"
          "  ceres_line_search_sufficient_function_decrease: "
       << d.solver.ceres.lineSearchSufficientFunctionDecrease
       << "\n"
          "  ceres_max_line_search_step_contraction: "
       << d.solver.ceres.maxLineSearchStepContraction
       << "\n"
          "  ceres_min_line_search_step_contraction: "
       << d.solver.ceres.minLineSearchStepContraction
       << "\n"
          "  ceres_max_num_line_search_step_size_iterations: "
       << d.solver.ceres.maxNumLineSearchStepSizeIterations
       << "\n"
          "  ceres_max_num_line_search_direction_restarts: "
       << d.solver.ceres.maxNumLineSearchDirectionRestarts
       << "\n"
          "  ceres_line_search_sufficient_curvature_decrease: "
       << d.solver.ceres.lineSearchSufficientCurvatureDecrease
       << "\n"
          "  ceres_max_line_search_step_expansion: "
       << d.solver.ceres.maxLineSearchStepExpansion
       << "\n"
          "  ceres_dogleg_type: "
       << d.solver.ceres.doglegType
       << "\n"
          "  ceres_use_nonmonotonic_steps: "
       << (d.solver.ceres.useNonmonotonicSteps ? 1 : 0)
       << "\n"
          "  ceres_max_consecutive_nonmonotonic_steps: "
       << d.solver.ceres.maxConsecutiveNonmonotonicSteps
       << "\n"
          "  ceres_max_solver_time_in_seconds: "
       << d.solver.ceres.maxSolverTimeInSeconds
       << "\n"
          "  ceres_num_threads: "
       << d.solver.ceres.numThreads
       << "\n"
          "  ceres_function_tolerance: "
       << d.solver.ceres.functionTolerance
       << "\n"
          "  ceres_gradient_tolerance: "
       << d.solver.ceres.gradientTolerance
       << "\n"
          "  ceres_parameter_tolerance: "
       << d.solver.ceres.parameterTolerance
       << "\n"
          "  ceres_initial_trust_region_radius: "
       << d.solver.ceres.initialTrustRegionRadius
       << "\n"
          "  ceres_max_trust_region_radius: "
       << d.solver.ceres.maxTrustRegionRadius
       << "\n"
          "  ceres_min_trust_region_radius: "
       << d.solver.ceres.minTrustRegionRadius
       << "\n"
          "  ceres_min_relative_decrease: "
       << d.solver.ceres.minRelativeDecrease
       << "\n"
          "  ceres_min_lm_diagonal: "
       << d.solver.ceres.minLmDiagonal
       << "\n"
          "  ceres_max_lm_diagonal: "
       << d.solver.ceres.maxLmDiagonal
       << "\n"
          "  ceres_max_num_consecutive_invalid_steps: "
       << d.solver.ceres.maxNumConsecutiveInvalidSteps
       << "\n"
          "  ceres_preconditioner_type: "
       << d.solver.ceres.preconditionerType
       << "\n"
          "  ceres_visibility_clustering_type: "
       << d.solver.ceres.visibilityClusteringType
       << "\n"
          "  ceres_dense_linear_algebra_library_type: \""
       << d.solver.ceres.denseLinearAlgebraLibraryType
       << "\"\n"
          "  ceres_sparse_linear_algebra_library_type: \""
       << d.solver.ceres.sparseLinearAlgebraLibraryType
       << "\"\n"
          "  ceres_linear_solver_ordering_type: "
       << d.solver.ceres.linearSolverOrderingType
       << "\n"
          "  ceres_use_explicit_schur_complement: "
       << (d.solver.ceres.useExplicitSchurComplement ? 1 : 0)
       << "\n"
          "  ceres_dynamic_sparsity: "
       << (d.solver.ceres.dynamicSparsity ? 1 : 0)
       << "\n"
          "  ceres_use_mixed_precision_solves: "
       << (d.solver.ceres.useMixedPrecisionSolves ? 1 : 0)
       << "\n"
          "  ceres_max_num_refinement_iterations: "
       << d.solver.ceres.maxNumRefinementIterations
       << "\n"
          "  ceres_min_linear_solver_iterations: "
       << d.solver.ceres.minLinearSolverIterations
       << "\n"
          "  ceres_max_linear_solver_iterations: "
       << d.solver.ceres.maxLinearSolverIterations
       << "\n"
          "  ceres_max_num_spse_iterations: "
       << d.solver.ceres.maxNumSpseIterations
       << "\n"
          "  ceres_use_spse_initialization: "
       << (d.solver.ceres.useSpseInitialization ? 1 : 0)
       << "\n"
          "  ceres_spse_tolerance: "
       << d.solver.ceres.spseTolerance
       << "\n"
          "  ceres_eta: "
       << d.solver.ceres.eta
       << "\n"
          "  ceres_jacobi_scaling: "
       << (d.solver.ceres.jacobiScaling ? 1 : 0)
       << "\n"
          "  ceres_use_inner_iterations: "
       << (d.solver.ceres.useInnerIterations ? 1 : 0)
       << "\n"
          "  ceres_inner_iteration_tolerance: "
       << d.solver.ceres.innerIterationTolerance
       << "\n"
          "  ceres_logging_type: "
       << d.solver.ceres.loggingType
       << "\n"
          "  ceres_minimizer_progress_to_stdout: "
       << (d.solver.ceres.minimizerProgressToStdout ? 1 : 0)
       << "\n"
          "  ceres_check_gradients: "
       << (d.solver.ceres.checkGradients ? 1 : 0)
       << "\n"
          "  ceres_gradient_check_relative_precision: "
       << d.solver.ceres.gradientCheckRelativePrecision
       << "\n"
          "  ceres_gradient_check_numeric_derivative_relative_step_size: "
       << d.solver.ceres.gradientCheckNumericDerivativeRelativeStepSize
       << "\n"
          "  ceres_trust_region_problem_dump_iterations: \""
       << d.solver.ceres.trustRegionProblemDumpIterations
       << "\"\n"
          "  ceres_trust_region_problem_dump_directory: \""
       << d.solver.ceres.trustRegionProblemDumpDirectory
       << "\"\n"
          "  ceres_trust_region_problem_dump_format_type: "
       << d.solver.ceres.trustRegionProblemDumpFormatType
       << "\n"
          "\n"
          "pipeline:\n"
          "  log_level: "
       << d.pipeline.logLevel
       << "\n"
          "  # debug: 1 also enables viz / summaries / profile outputs\n"
          "  debug: "
       << (d.pipeline.debug ? 1 : 0)
       << "\n"
          "  detection_timeout_ms: "
       << d.pipeline.detectionTimeoutMs
       << "\n"
          "  parallel_detections: "
       << (d.pipeline.parallelDetections ? 1 : 0)
       << "\n"
          "  # detect_workers: 0 means auto in the pool; default 8\n"
          "  detect_workers: "
       << d.pipeline.detectWorkers
       << "\n"
          "  cache_decoded_frames: "
       << (d.pipeline.cacheDecodedFrames ? 1 : 0)
       << "\n"
          "  decoded_frame_cache_dir: \""
       << d.pipeline.decodedFrameCacheDir
       << "\"\n"
          "  # Post-detect: min convex hull area of 2D points / image area per frame; 0 = off.\n"
          "  min_convex_hull_image_area_ratio: "
       << d.pipeline.minConvexHullImageAreaRatio
       << "\n"
          "  # Optional frame gates (full-resolution image; 0 / negatives = off).\n"
          "  frame_quality:\n"
          "    min_laplacian_variance: "
       << d.pipeline.frameQuality.minLaplacianVariance
       << "\n"
          "    min_mean_luma: "
       << d.pipeline.frameQuality.minMeanLuma
       << "\n"
          "    max_mean_luma: "
       << d.pipeline.frameQuality.maxMeanLuma
       << "\n"
          "    clahe_enabled: "
       << (d.pipeline.frameQuality.claheEnabled ? 1 : 0)
       << "\n"
          "    clahe_clip_limit: "
       << d.pipeline.frameQuality.claheClipLimit
       << "\n"
          "    clahe_tile_size: "
       << d.pipeline.frameQuality.claheTileSize
       << "\n"
          "  # Checkerboard-only post-detect geometry (0 = disabled).\n"
          "  checkerboard:\n"
          "    max_quad_angle_deviation_deg: "
       << d.pipeline.checkerboard.maxQuadAngleDeviationDeg
       << "\n"
          "    max_side_length_ratio: "
       << d.pipeline.checkerboard.maxSideLengthRatio
       << "\n"
          "    max_homography_rms_px: "
       << d.pipeline.checkerboard.maxHomographyRmsPx
       << "\n"
          "\n"
          "# compare_all:  # used when mode is compare-all\n"
          "#   radial_poly_forward_terms: [4, 5, 7]  # optional sweep for radial_poly_cam\n"
          "#   # Optional coefficient-count sweeps for other polynomial-friendly models.\n"
          "#   # Each entry controls the forward distortion coefficient vector length (truncating "
          "extra terms).\n"
          "#   opencv_fisheye_forward_terms: [2, 3, 4]\n"
          "#   pinhole_radial_symmetric_forward_terms: [2, 3, 4, 5]\n"
          "#   kannala_brandt_fisheye_forward_terms: [2, 3, 4]\n"
          "#   brown_conrady_thin_prism_forward_terms: [5, 7, 9]\n"
          "\n"
          "# --- Legacy flat keys (still supported at file root) ----------------------\n"
          "# images_dir: \"\"\n"
          "# target: checkerboard\n"
          "# camera_model: pinhole_radtan_dual\n"
          "# max_iterations: 500\n"
          "\n";
}

bool validateCalibrationRunConfig(const CalibrationRunConfig &cfg, std::string *err) {
    if (!(cfg.solver.minFocal > 0.0) || !(cfg.solver.maxFocal > cfg.solver.minFocal)) {
        if (err)
            *err = "solver.min_focal / solver.max_focal invalid (need 0 < min < max)";
        return false;
    }
    if (cfg.pipeline.detectionTimeoutMs <= 0) {
        if (err)
            *err = "pipeline.detection_timeout_ms must be > 0";
        return false;
    }
    if (cfg.pipeline.detectWorkers < 0) {
        if (err)
            *err = "pipeline.detect_workers must be >= 0";
        return false;
    }
    if (cfg.pipeline.frameQuality.claheTileSize < 2) {
        if (err)
            *err = "pipeline.frame_quality.clahe_tile_size must be >= 2";
        return false;
    }
    if (!(cfg.pipeline.frameQuality.claheClipLimit > 0.0)) {
        if (err)
            *err = "pipeline.frame_quality.clahe_clip_limit must be > 0";
        return false;
    }
    if (cfg.targetId == "doe") {
        if (!(cfg.doe.wavelengthUm > 0.0F) || !(cfg.doe.periodXUm > 0.0F) ||
            !(cfg.doe.periodYUm > 0.0F)) {
            if (err) {
                *err = "target_geometry.doe: lambda_um and period_x_um / period_y_um must be > 0";
            }
            return false;
        }
    }
    auto validateTermList = [&](const std::vector<int> &terms, const char *key) -> bool {
        for (int t : terms) {
            if (t < 1 || t > 32) {
                if (err) {
                    *err = std::string("compare_all.") + key + " entries must be in [1, 32]";
                }
                return false;
            }
        }
        return true;
    };
    if (!validateTermList(cfg.compareAll.radialPolyForwardTerms, "radial_poly_forward_terms"))
        return false;
    if (!validateTermList(cfg.compareAll.opencvFisheyeForwardTerms, "opencv_fisheye_forward_terms"))
        return false;
    if (!validateTermList(cfg.compareAll.pinholeRadialSymmetricForwardTerms,
                          "pinhole_radial_symmetric_forward_terms"))
        return false;
    if (!validateTermList(cfg.compareAll.kannalaBrandtFisheyeForwardTerms,
                          "kannala_brandt_fisheye_forward_terms"))
        return false;
    if (!validateTermList(cfg.compareAll.brownConradyThinPrismForwardTerms,
                          "brown_conrady_thin_prism_forward_terms"))
        return false;
    const double hullRatio = cfg.pipeline.minConvexHullImageAreaRatio;
    if (hullRatio < 0.0 || hullRatio > 1.0) {
        if (err) {
            *err = "pipeline.min_convex_hull_image_area_ratio must be in [0, 1] (0 = disabled)";
        }
        return false;
    }
    if (cfg.mode == "validate-intrinsics") {
        if (cfg.referenceCalibrationJsonPath.empty()) {
            if (err) {
                *err = "mode validate-intrinsics requires paths.reference_calibration_json "
                       "(or legacy reference_calibration_json at file root) to point to a "
                       "calibration_result.json — path is empty";
            }
            return false;
        }
        const std::filesystem::path refPath(cfg.referenceCalibrationJsonPath);
        std::error_code ec;
        if (!std::filesystem::exists(refPath, ec)) {
            if (err) {
                *err = "mode validate-intrinsics: reference calibration file does not exist: " +
                       cfg.referenceCalibrationJsonPath;
            }
            return false;
        }
        if (!std::filesystem::is_regular_file(refPath, ec)) {
            if (err) {
                *err = "mode validate-intrinsics: reference calibration path must be a regular "
                       "file (not a directory): " +
                       cfg.referenceCalibrationJsonPath;
            }
            return false;
        }
    }
    return true;
}

} // namespace calib::core
