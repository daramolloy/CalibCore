/**
 * @file CalibrationRunConfig.hpp
 * @brief Single hierarchical experiment configuration for @c CalibCore (YAML/JSON).
 *
 * Supports:
 * - **Nested** layout (preferred): @c modules, @c paths, @c target_geometry (@c planar / @c doe),
 * @c solver, @c pipeline
 * - **Legacy flat** keys at file root (backward compatible with older experiment files)
 *
 * Nested maps override flat keys when both are present.
 *
 * **Scope:** This struct holds **run-level** hyperparameters (solver bounds, Ceres options,
 * pipeline timing, frame-quality gates, checkerboard geometry thresholds). Defaults live in field
 * initializers and @ref makeDefaultCalibrationRunConfig; the run config file supplies all
 * parameters (the app only takes `--config` and `--image`). **Detector-internal** constants (e.g.
 * OpenCV @c findChessboardCorners flags, subpixel window sizes, ArUco blob params) are **not**
 * duplicated here unless wired through
 * @c target_config or future extensions.
 */
#pragma once

#include <ostream>
#include <string>
#include <vector>

#include "calib/core/Types.hpp"

namespace calib::core {

/**
 * Optional per-frame gates before target detection (computed on the full-resolution image used for
 * detection). Use 0 or negative sentinels to disable each check.
 */
struct FrameQualitySettings {
    /** Mean squared Laplacian; 0 = disabled (always pass blur check). */
    double minLaplacianVariance{0.0};
    /** Mean luma in [0,255]; < 0 = no minimum. */
    double minMeanLuma{-1.0};
    /** Mean luma upper bound; use > 255 or < 0 to disable (recommended: set 0–255 when used). */
    double maxMeanLuma{-1.0};
    /** Apply CLAHE to grayscale passed into detectors (off by default). */
    bool claheEnabled{false};
    double claheClipLimit{2.0};
    int claheTileSize{8};
};

/**
 * Checkerboard-only geometry checks after OpenCV finds the full grid (all disabled by default).
 * For circular/dot grids, prefer detector-internal logic; global CLAHE is coordinated for @c
 * circular.
 */
struct CheckerboardPipelineSettings {
    /** Max |angle−90°| per chessboard cell corner; 0 = disabled. */
    double maxQuadAngleDeviationDeg{0.0};
    /** Max side length ratio (long/short) per cell quad; 0 = disabled (typical: 1.2–1.4). */
    double maxSideLengthRatio{0.0};
    /** Planar homography RMS reprojection (px); 0 = disabled. */
    double maxHomographyRmsPx{0.0};
};

/** Planar board / grid geometry (checkerboard, ChArUco, circle grids, AprilTag / ArUco layouts). */
struct PlanarTargetGeometry {
    int rows{6};
    int cols{9};
    float squareSizeMeters{0.025F};
};

/** DoE grating parameters (µm). Used when @c modules.target is @c doe . */
struct DoeTargetGeometry {
    float wavelengthUm{0.6328F};
    float periodXUm{43.9F};
    float periodYUm{43.9F};
};

/** Detection, logging, and frame-cache options for a calibration run. */
struct PipelineSettings {
    std::string logLevel{"info"};
    bool debug{false};
    int detectionTimeoutMs{5000};
    bool parallelDetections{true};
    /** Parallel detection worker count (0 = auto in the detector pool). */
    int detectWorkers{8};
    bool cacheDecodedFrames{false};
    std::string decodedFrameCacheDir{".cache/decoded_frames"};
    FrameQualitySettings frameQuality{};
    CheckerboardPipelineSettings checkerboard{};
    /**
     * After detection: require each frame's convex hull of 2D points to cover at least this
     * fraction of the image area (width×height). 0 = disabled. Typical: 0.8 for strong
     * image-spanning targets.
     */
    double minConvexHullImageAreaRatio{0.0};
};

/**
 * Options for @c mode: compare-all (sweeps over models and optional parameterizations).
 */
struct CompareAllSettings {
    /**
     * Forward θ→ρ polynomial term counts for @c radial_poly_cam.
     * Empty: one solve per model using the default initial coefficient count (schema / app
     * default). Non-empty: one additional solve per listed count for @c radial_poly_cam only.
     */
    std::vector<int> radialPolyForwardTerms{};

    /**
     * Optional forward distortion term counts for @c opencv_fisheye (and by extension its
     * polynomial). Empty means: one solve per model using the default initial coefficient count.
     */
    std::vector<int> opencvFisheyeForwardTerms{};

    /**
     * Optional forward distortion term counts for @c pinhole_radial_symmetric.
     * Empty means: one solve per model using the default initial coefficient count.
     */
    std::vector<int> pinholeRadialSymmetricForwardTerms{};

    /**
     * Optional forward distortion term counts for @c kannala_brandt_fisheye.
     * Empty means: one solve per model using the default initial coefficient count.
     */
    std::vector<int> kannalaBrandtFisheyeForwardTerms{};

    /**
     * Optional forward distortion term counts for @c brown_conrady_thin_prism.
     * Empty means: one solve per model using the default initial coefficient count.
     */
    std::vector<int> brownConradyThinPrismForwardTerms{};
};

/**
 * Full run configuration: module ids, paths, grid geometry, @ref SolverOptions, @ref
 * PipelineSettings.
 * @c solver.maxIterations defaults to @c 500 for the main application (struct @ref SolverOptions
 * alone defaults to 100).
 */
struct CalibrationRunConfig {
    int configVersion{1};
    std::string mode{"single"};
    std::string imagesDir{};
    /**
     * How @c --image is interpreted: @c "directory" (folder of images) or @c "file" (single image).
     * Empty = auto: @c doe uses @c file; all other targets use @c directory.
     */
    std::string imageInputKind{};
    /**
     * Path to a prior @c outputs/calibration_result.json (or compatible export) for
     * @c mode validate-intrinsics: intrinsics and distortion are loaded from this file and held
     * fixed while poses are optimized on new images.
     */
    std::string referenceCalibrationJsonPath{};
    std::string targetConfigPath{};
    std::string targetId{"checkerboard"};
    std::string cameraModelId{"pinhole_radtan_dual"};
    std::string solverId{"ceres"};
    std::string eepromLayoutId{"intrinsic_crc32_v1"};
    /** Grid / board pitch for planar targets; ignored by DoE detection (use @ref doe). */
    PlanarTargetGeometry planar{};
    /** Grating physics for @c doe; ignored for planar targets. */
    DoeTargetGeometry doe{};
    SolverOptions solver{};
    PipelineSettings pipeline{};
    CompareAllSettings compareAll{};

    /** Set when merged from @c --config (not serialized). */
    std::string loadedFromPath{};
};

/** Application-consistent defaults (@c solver.maxIterations 500, etc.). */
CalibrationRunConfig makeDefaultCalibrationRunConfig();

/**
 * Load YAML/JSON (OpenCV FileStorage). Applies legacy flat keys, then nested sections (nested
 * wins).
 * @return false on parse/open failure; @p errorMessage may be set.
 */
bool loadCalibrationRunConfigFromFile(const std::string &path, CalibrationRunConfig &out,
                                      std::string *errorMessage = nullptr);

/** Emit a commented default YAML template (OpenCV-compatible) to @p os. */
void writeDefaultCalibrationRunConfigYaml(std::ostream &os);

/**
 * Validate bounds needed for a sane run (focal limits, detection timeouts, CLAHE).
 * @param err If non-null and return is @c false, receives a short English message.
 */
bool validateCalibrationRunConfig(const CalibrationRunConfig &cfg, std::string *err = nullptr);

} // namespace calib::core
