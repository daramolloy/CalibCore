/**
 * @file Types.hpp
 * @brief Shared value types for observations, intrinsics, solver options, and calibration results.
 *
 * Conventions:
 * - Target-frame 3D points (`pointInTarget`) use the calibration target’s coordinate system.
 * - Camera-frame rays (`unproject`) are unit direction vectors in the camera coordinate system
 *   (OpenCV-style: +Z forward, +X right, +Y down).
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace calib::core {

/** 2D pixel coordinates (distorted image plane). */
struct Vec2 {
    double x{0.0};
    double y{0.0};
};

/** 3D vector (e.g. direction in camera frame or point before projection). */
struct Vec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

/** Row-major 3×3 matrix (e.g. rotation). */
struct Mat3 {
    double data[9]{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
};

struct Pose {
    Mat3 rotation{};
    Vec3 translation{};
};

/** One detected keypoint: image pixel and corresponding target-frame 3D point. */
struct KeypointObservation {
    int pointId{-1};
    Vec2 pixel{};
    Vec3 pointInTarget{};
    double confidence{1.0};
};

/** Per-frame detection result for a single image. */
struct FrameObservations {
    std::string frameId{};
    int imageWidth{0};
    int imageHeight{0};
    std::vector<KeypointObservation> keypoints{};
    std::optional<Pose> targetPoseInCamera{};
};

/** All frames for one calibration run. */
struct ObservationSet {
    std::vector<FrameObservations> frames{};
    std::string targetType{};
};

/** Recommended minimum frames and policy hints for a given target type (not a hard gate). */
struct CaptureRequirements {
    enum class Policy { SingleFrame, MultiFrame, SequenceWithDiversity };

    Policy policy{Policy::MultiFrame};
    std::size_t minFrames{10};
};

/** Named distortion or undistortion coefficient vector (interpretation is model-specific). */
struct DistortionModel {
    std::string name{"none"};
    std::vector<double> coefficients{};
};

/**
 * Pinhole intrinsics: focal lengths, principal point, optional skew.
 * Matches a camera matrix K with skew: [fx, skew, cx; 0, fy, cy; 0, 0, 1].
 */
struct IntrinsicParameters {
    double fx{0.0};
    double fy{0.0};
    double cx{0.0};
    double cy{0.0};
    double skew{0.0};
};

/**
 * Full camera parameter bundle passed to the solver and camera models.
 * Forward distortion maps ideal rays to measured pixels; backward undistortion maps pixels to rays.
 */
struct ParameterBlock {
    std::string cameraModelId{};
    IntrinsicParameters intrinsics{};

    DistortionModel forwardDistortion{};
    DistortionModel backwardUndistortion{};
};

struct CalibrationQuality {
    double rmsReprojectionError{0.0};
    double maxReprojectionError{0.0};
};

/** Per-point reprojection error distribution (Euclidean pixel distance), after a successful solve.
 */
struct ReprojectionErrorDistribution {
    bool valid{false};
    std::size_t totalPoints{0};
    std::size_t frameCount{0};
    double rmsPx{0.0};
    double meanAbsPx{0.0};
    double medianAbsPx{0.0};
    double stdDevAbsPx{0.0};
    double minAbsPx{0.0};
    double maxAbsPx{0.0};
    double p90AbsPx{0.0};
    double p95AbsPx{0.0};
    double p99AbsPx{0.0};
    /** Parallel to @ref CalibrationResult::frameDiagnostics order (mean absolute error per frame).
     */
    std::vector<double> perFrameMeanAbsPx{};
};

/** Horizontal / vertical / diagonal full-field angles (degrees) for rectilinear pinhole FOV
 * estimates. */
struct RectilinearFovDegrees {
    double horizontal{0.0};
    double vertical{0.0};
    double diagonal{0.0};
    /** When false, values are not meaningful (e.g. fisheye / omni — use model-specific tooling). */
    bool applicable{false};
};

/** Per-frame residual statistics after solve. */
struct FrameDiagnostics {
    std::string frameId{};
    std::size_t pointCount{0};
    double rmsReprojectionError{0.0};
    double maxReprojectionError{0.0};
    Vec3 angleAxis{};
    Vec3 translation{};
};

/**
 * Approximate standard errors of intrinsic parameters from the Ceres covariance of the
 * Gauss–Newton / LM solution (marginal covariance of the intrinsic / distortion blocks).
 * Interpretation caveats: bundle adjustment has gauge freedom; bounds and parameterization affect
 * the reported matrix. See README (intrinsic uncertainty).
 */
struct IntrinsicUncertaintyDiagnostics {
    bool valid{false};
    /** Set when @a valid is false or when computation was attempted but failed. */
    std::string failureReason{};
    double fxStdDev{0.0};
    double fyStdDev{0.0};
    double cxStdDev{0.0};
    double cyStdDev{0.0};
    double skewStdDev{0.0};
    /** Parallel to @c ParameterBlock::forwardDistortion.coefficients. */
    std::vector<double> forwardDistortionStdDev{};
    /**
     * max(std dev) / min(std dev) over the five intrinsics; rough scale for how uneven
     * observability is (not a formal Hessian condition number).
     */
    double intrinsicsStdDevSpreadRatio{0.0};
};

/** Output of a calibration solve (single model or best-of-compare-all). */
struct CalibrationResult {
    ParameterBlock parameters{};
    CalibrationQuality quality{};
    std::vector<FrameDiagnostics> frameDiagnostics{};
    bool converged{false};
    std::string solverSummary{};
    /** Filled when @c SolverOptions::computeIntrinsicCovariance is true (Ceres solver only). */
    IntrinsicUncertaintyDiagnostics intrinsicUncertainty{};
};

/**
 * Mirror of @c ceres::Solver::Options fields we can load from YAML or argv.
 * String members must match Ceres @c StringTo* parsers (see @c ceres/types.h).
 * Empty @c denseLinearAlgebraLibraryType / @c sparseLinearAlgebraLibraryType leaves the
 * Ceres-built default in effect when wiring.
 *
 * Not exposed (need @c Problem-specific structures): @c linear_solver_ordering,
 * @c inner_iteration_ordering, @c residual_blocks_for_subset_preconditioner.
 */
struct CeresOptimizerSettings {
    std::string linearSolverType{"DENSE_SCHUR"};
    std::string trustRegionStrategyType{"LEVENBERG_MARQUARDT"};
    std::string minimizerType{"TRUST_REGION"};
    std::string lineSearchDirectionType{"LBFGS"};
    std::string lineSearchType{"WOLFE"};
    std::string nonlinearConjugateGradientType{"FLETCHER_REEVES"};
    int maxLbfgsRank{20};
    bool useApproximateEigenvalueBfgsScaling{false};
    std::string lineSearchInterpolationType{"CUBIC"};
    double minLineSearchStepSize{1e-9};
    double lineSearchSufficientFunctionDecrease{1e-4};
    double maxLineSearchStepContraction{1e-3};
    double minLineSearchStepContraction{0.6};
    int maxNumLineSearchStepSizeIterations{20};
    int maxNumLineSearchDirectionRestarts{5};
    double lineSearchSufficientCurvatureDecrease{0.9};
    double maxLineSearchStepExpansion{10.0};
    std::string doglegType{"TRADITIONAL_DOGLEG"};
    bool useNonmonotonicSteps{false};
    int maxConsecutiveNonmonotonicSteps{5};
    double maxSolverTimeInSeconds{1e9};
    /** @c <= 0 → @c hardware_concurrency (min 1) when wiring. */
    int numThreads{1};
    double functionTolerance{1e-6};
    double gradientTolerance{1e-10};
    double parameterTolerance{1e-8};
    double initialTrustRegionRadius{1e4};
    double maxTrustRegionRadius{1e16};
    double minTrustRegionRadius{1e-32};
    double minRelativeDecrease{1e-3};
    double minLmDiagonal{1e-6};
    double maxLmDiagonal{1e32};
    int maxNumConsecutiveInvalidSteps{5};
    std::string preconditionerType{"JACOBI"};
    std::string visibilityClusteringType{"CANONICAL_VIEWS"};
    std::string denseLinearAlgebraLibraryType{};
    std::string sparseLinearAlgebraLibraryType{};
    std::string linearSolverOrderingType{"AMD"};
    bool useExplicitSchurComplement{false};
    bool dynamicSparsity{false};
    bool useMixedPrecisionSolves{false};
    int maxNumRefinementIterations{0};
    int minLinearSolverIterations{0};
    int maxLinearSolverIterations{500};
    int maxNumSpseIterations{5};
    bool useSpseInitialization{false};
    double spseTolerance{0.1};
    double eta{0.1};
    bool jacobiScaling{true};
    bool useInnerIterations{false};
    double innerIterationTolerance{1e-3};
    std::string loggingType{"PER_MINIMIZER_ITERATION"};
    bool minimizerProgressToStdout{false};
    bool checkGradients{false};
    double gradientCheckRelativePrecision{1e-8};
    double gradientCheckNumericDerivativeRelativeStepSize{1e-6};
    /** Comma-separated minimizer iterations to dump; empty disables. */
    std::string trustRegionProblemDumpIterations{};
    std::string trustRegionProblemDumpDirectory{"/tmp"};
    std::string trustRegionProblemDumpFormatType{"TEXTFILE"};
};

/**
 * Bounds, iteration limits, and Ceres @c Solver::Options (see @ref CeresOptimizerSettings).
 */
struct SolverOptions {
    int maxIterations{100};
    bool useRobustLoss{true};
    double robustLossScale{1.0};
    double minFocal{1.0};
    double maxFocal{100000.0};
    double maxAbsSkew{200.0};
    double maxAbsDistortionCoeff{2.0};
    bool enableOutlierRejection{true};
    double outlierPercentile{0.90};
    double outlierThresholdFloorPx{2.5};
    /**
     * When true, Ceres keeps intrinsics and forward distortion fixed and only optimizes per-frame
     * poses. Used with @c mode validate-intrinsics and a loaded reference @c
     * calibration_result.json.
     */
    bool fixIntrinsicsAndDistortion{false};

    /**
     * After a full BA solve (+ optional per-point outlier pass), drop whole frames whose RMS
     * reprojection is far above the median (robust to a few bad captures), then re-solve with
     * warm-started intrinsics. Disabled for DoE single-frame targets. Set @ref
     * frameOutlierRmsMedianMultiplier to 0 to disable the median rule only.
     */
    bool enableFrameOutlierRejection{false};
    /** Outer BA rounds (initial solve + at most @c frameOutlierMaxPasses - 1 redos after drops). */
    int frameOutlierMaxPasses{2};
    /** Drop frame if its RMS exceeds @a median(frame RMS) * this factor (typ. 4–8). 0 = disabled.
     */
    double frameOutlierRmsMedianMultiplier{5.0};
    /** Also require frame RMS above this (px) to drop, so good frames are not culled when spread is
     * tight. 0 = use median rule only. */
    double frameOutlierMinAbsoluteRmsPx{2.5};
    /** Do not drop if fewer than this many frames would remain (planar multi-frame). */
    std::size_t frameOutlierMinRemainingFrames{6};
    /**
     * If true, after the final Ceres solve the solver requests marginal covariance for intrinsics
     * (and forward distortion if present) and fills @c CalibrationResult::intrinsicUncertainty.
     * Adds cost; may fail for singular gauge (see README).
     */
    bool computeIntrinsicCovariance{false};

    CeresOptimizerSettings ceres{};
};

/** Result of target-specific checks on the full observation set (e.g. usable detections). */
struct DetectionQuality {
    bool valid{false};
    double score{0.0};
    std::string reason{};
};

} // namespace calib::core
