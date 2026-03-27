/**
 * @file test_calibration_run_config.cpp
 * @brief Unit tests for @ref calib::core::CalibrationRunConfig load/save defaults.
 */
#include <cassert>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>

#include <filesystem>

#include <opencv2/core/utils/logger.hpp>

#include "calib/core/CalibrationRunConfig.hpp"

namespace fs = std::filesystem;

static fs::path writeTempFile(std::string_view basename, std::string_view content) {
    const auto dir = fs::temp_directory_path() / "calibcore_CalibrationRunConfig_test";
    fs::create_directories(dir);
    const auto path = dir / basename;
    std::ofstream out(path, std::ios::binary);
    out << content;
    out.close();
    return path;
}

static void test_make_default() {
    const auto d = calib::core::makeDefaultCalibrationRunConfig();
    assert(d.configVersion == 1);
    assert(d.mode == "single");
    assert(d.targetId == "checkerboard");
    assert(d.cameraModelId == "pinhole_radtan_dual");
    assert(d.solverId == "ceres");
    assert(d.eepromLayoutId == "intrinsic_crc32_v1");
    assert(d.planar.rows == 6);
    assert(d.planar.cols == 9);
    assert(std::abs(d.planar.squareSizeMeters - 0.025F) < 1e-6F);
    assert(std::abs(d.doe.wavelengthUm - 0.6328F) < 1e-5F);
    assert(std::abs(d.doe.periodXUm - 43.9F) < 1e-4F);
    assert(std::abs(d.doe.periodYUm - 43.9F) < 1e-4F);
    assert(d.solver.maxIterations == 500);
    assert(d.solver.useRobustLoss);
    assert(std::abs(d.solver.robustLossScale - 1.0) < 1e-9);
    assert(std::abs(d.solver.minFocal - 1.0) < 1e-9);
    assert(std::abs(d.solver.maxFocal - 100000.0) < 1e-6);
    assert(d.solver.enableOutlierRejection);
    assert(std::abs(d.solver.outlierPercentile - 0.90) < 1e-9);
    assert(std::abs(d.solver.outlierThresholdFloorPx - 2.5) < 1e-9);
    assert(d.solver.ceres.linearSolverType == "DENSE_SCHUR");
    assert(d.solver.ceres.trustRegionStrategyType == "LEVENBERG_MARQUARDT");
    assert(std::abs(d.solver.ceres.functionTolerance - 1e-6) < 1e-15);
    assert(std::abs(d.solver.ceres.gradientTolerance - 1e-10) < 1e-18);
    assert(std::abs(d.solver.ceres.parameterTolerance - 1e-8) < 1e-16);
    assert(d.solver.ceres.numThreads == 1);
    assert(d.solver.ceres.minimizerType == "TRUST_REGION");
    assert(d.pipeline.detectionTimeoutMs == 5000);
    assert(d.pipeline.parallelDetections);
    assert(d.pipeline.detectWorkers == 8);
    assert(!d.pipeline.debug);
    assert(d.pipeline.logLevel == "info");

    std::string err{};
    assert(calib::core::validateCalibrationRunConfig(d, &err));
    assert(err.empty());
}

static void test_validate_hull_ratio_bounds() {
    auto bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.pipeline.minConvexHullImageAreaRatio = 1.5;
    std::string err{};
    assert(!calib::core::validateCalibrationRunConfig(bad, &err));
    assert(!err.empty());
}

static void test_validate_compare_all_radial_terms() {
    auto bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.compareAll.radialPolyForwardTerms = {0, 5};
    std::string err{};
    assert(!calib::core::validateCalibrationRunConfig(bad, &err));
    assert(!err.empty());

    bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.compareAll.radialPolyForwardTerms = {33};
    assert(!calib::core::validateCalibrationRunConfig(bad, nullptr));

    bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.compareAll.radialPolyForwardTerms = {3, 7, 9};
    assert(calib::core::validateCalibrationRunConfig(bad, &err));
}

static void test_load_compare_all_nested() {
    const std::string yaml = R"(%YAML:1.0
---
compare_all:
  radial_poly_forward_terms: [3, 5, 7]
)";
    const auto path = writeTempFile("compare_all_nested.yaml", yaml);
    calib::core::CalibrationRunConfig cfg{};
    std::string err{};
    assert(calib::core::loadCalibrationRunConfigFromFile(path.string(), cfg, &err));
    assert(cfg.compareAll.radialPolyForwardTerms.size() == 3U);
    assert(cfg.compareAll.radialPolyForwardTerms[0] == 3);
    assert(cfg.compareAll.radialPolyForwardTerms[1] == 5);
    assert(cfg.compareAll.radialPolyForwardTerms[2] == 7);
}

static void test_validate_bounds() {
    auto bad = calib::core::makeDefaultCalibrationRunConfig();
    std::string err{};
    bad.solver.minFocal = 100.0;
    bad.solver.maxFocal = 50.0;
    assert(!calib::core::validateCalibrationRunConfig(bad, &err));
    assert(!err.empty());

    bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.pipeline.detectionTimeoutMs = 0;
    assert(!calib::core::validateCalibrationRunConfig(bad, nullptr));

    bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.pipeline.detectWorkers = -1;
    assert(!calib::core::validateCalibrationRunConfig(bad, nullptr));

    bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.pipeline.frameQuality.claheTileSize = 1;
    assert(!calib::core::validateCalibrationRunConfig(bad, nullptr));

    bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.pipeline.frameQuality.claheClipLimit = 0.0;
    assert(!calib::core::validateCalibrationRunConfig(bad, nullptr));

    bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.mode = "validate-intrinsics";
    err.clear();
    assert(!calib::core::validateCalibrationRunConfig(bad, &err));
    assert(err.find("empty") != std::string::npos);

    bad.referenceCalibrationJsonPath = "/nonexistent/calibration_result.json";
    err.clear();
    assert(!calib::core::validateCalibrationRunConfig(bad, &err));
    assert(err.find("does not exist") != std::string::npos);

    bad.referenceCalibrationJsonPath = writeTempFile("ref_calib.json", "{}").string();
    assert(calib::core::validateCalibrationRunConfig(bad, nullptr));
}

static void test_load_legacy_flat() {
    const std::string yaml = R"(%YAML:1.0
---
mode: compare-all
target: charuco
camera_model: pinhole
solver: ceres
eeprom_layout: basic_v1
rows: 7
cols: 8
square_size: 0.03
max_iterations: 123
detection_timeout_ms: 8000
robust_loss: 0
robust_loss_scale: 2.0
min_focal: 10.0
max_focal: 50000.0
max_abs_skew: 50.0
max_abs_distortion: 1.5
outlier_percentile: 0.85
outlier_threshold_floor_px: 3.0
outlier_rejection: 0
parallel_detections: 0
detect_workers: 2
debug: 1
log_level: warn
cache_decoded_frames: 1
decoded_frame_cache_dir: /tmp/cache_test
images_dir: /data/img
target_config: /data/target.yaml
)";
    const auto path = writeTempFile("legacy_flat.yaml", yaml);
    calib::core::CalibrationRunConfig cfg{};
    std::string err{};
    assert(calib::core::loadCalibrationRunConfigFromFile(path.string(), cfg, &err));
    assert(cfg.mode == "compare-all");
    assert(cfg.targetId == "charuco");
    assert(cfg.cameraModelId == "pinhole");
    assert(cfg.planar.rows == 7);
    assert(cfg.planar.cols == 8);
    assert(std::abs(cfg.planar.squareSizeMeters - 0.03F) < 1e-5F);
    assert(cfg.solver.maxIterations == 123);
    assert(!cfg.solver.useRobustLoss);
    assert(std::abs(cfg.solver.robustLossScale - 2.0) < 1e-9);
    assert(std::abs(cfg.solver.minFocal - 10.0) < 1e-9);
    assert(std::abs(cfg.solver.maxFocal - 50000.0) < 1e-6);
    assert(std::abs(cfg.solver.maxAbsSkew - 50.0) < 1e-9);
    assert(std::abs(cfg.solver.maxAbsDistortionCoeff - 1.5) < 1e-9);
    assert(!cfg.solver.enableOutlierRejection);
    assert(std::abs(cfg.solver.outlierPercentile - 0.85) < 1e-9);
    assert(std::abs(cfg.solver.outlierThresholdFloorPx - 3.0) < 1e-9);
    assert(cfg.pipeline.detectionTimeoutMs == 8000);
    assert(!cfg.pipeline.parallelDetections);
    assert(cfg.pipeline.detectWorkers == 2);
    assert(cfg.pipeline.debug);
    assert(cfg.pipeline.logLevel == "warn");
    assert(cfg.pipeline.cacheDecodedFrames);
    assert(cfg.pipeline.decodedFrameCacheDir == "/tmp/cache_test");
    assert(cfg.imagesDir == "/data/img");
    assert(cfg.targetConfigPath == "/data/target.yaml");
    assert(cfg.loadedFromPath == path.string());
}

static void test_nested_overrides_flat() {
    const std::string yaml = R"(%YAML:1.0
---
max_iterations: 40
detection_timeout_ms: 3000
target: checkerboard
modules:
  target: doe
  camera_model: pinhole
solver:
  max_iterations: 999
  robust_loss: 1
pipeline:
  detection_timeout_ms: 9999
  debug: 1
target_geometry:
  rows: 5
  cols: 10
  square_size: 0.04
)";
    const auto path = writeTempFile("nested_override.yaml", yaml);
    calib::core::CalibrationRunConfig cfg{};
    assert(calib::core::loadCalibrationRunConfigFromFile(path.string(), cfg, nullptr));
    assert(cfg.targetId == "doe");
    assert(cfg.cameraModelId == "pinhole");
    assert(cfg.solver.maxIterations == 999);
    assert(cfg.solver.useRobustLoss);
    assert(cfg.pipeline.detectionTimeoutMs == 9999);
    assert(cfg.pipeline.debug);
    assert(cfg.planar.rows == 5);
    assert(cfg.planar.cols == 10);
    assert(std::abs(cfg.planar.squareSizeMeters - 0.04F) < 1e-5F);
}

static void test_nested_paths_only() {
    const std::string yaml = R"(%YAML:1.0
---
modules:
  target: circular
paths:
  images_dir: /c/images
  target_config: /c/t.yaml
pipeline:
  log_level: error
)";
    const auto path = writeTempFile("paths_only.yaml", yaml);
    calib::core::CalibrationRunConfig cfg{};
    assert(calib::core::loadCalibrationRunConfigFromFile(path.string(), cfg, nullptr));
    assert(cfg.targetId == "circular");
    assert(cfg.imagesDir == "/c/images");
    assert(cfg.targetConfigPath == "/c/t.yaml");
    assert(cfg.pipeline.logLevel == "error");
    assert(cfg.solver.maxIterations == 500);
}

static void test_load_missing_file() {
    calib::core::CalibrationRunConfig cfg = calib::core::makeDefaultCalibrationRunConfig();
    std::string err{};
    assert(!calib::core::loadCalibrationRunConfigFromFile(
        "/nonexistent/path/that/does/not/exist.yaml", cfg, &err));
    assert(!err.empty());
}

static void test_dump_roundtrip_key_fields() {
    std::ostringstream dumped{};
    calib::core::writeDefaultCalibrationRunConfigYaml(dumped);
    const auto path = writeTempFile("dump_roundtrip.yaml", dumped.str());
    calib::core::CalibrationRunConfig cfg{};
    std::string err{};
    assert(calib::core::loadCalibrationRunConfigFromFile(path.string(), cfg, &err));
    const auto d = calib::core::makeDefaultCalibrationRunConfig();
    assert(cfg.targetId == d.targetId);
    assert(cfg.solver.maxIterations == d.solver.maxIterations);
    assert(cfg.pipeline.detectionTimeoutMs == d.pipeline.detectionTimeoutMs);
    assert(cfg.solver.enableOutlierRejection == d.solver.enableOutlierRejection);
    assert(cfg.planar.rows == d.planar.rows);
    assert(cfg.planar.cols == d.planar.cols);
    assert(std::abs(cfg.planar.squareSizeMeters - d.planar.squareSizeMeters) < 1e-6F);
}

static void test_validate_doe_requires_physics() {
    auto bad = calib::core::makeDefaultCalibrationRunConfig();
    bad.targetId = "doe";
    bad.doe.wavelengthUm = 0.0F;
    std::string err{};
    assert(!calib::core::validateCalibrationRunConfig(bad, &err));
    assert(!err.empty());
}

/** Comment-free YAML (OpenCV FileStorage is picky); must match default semantics. */
static void test_parse_clean_nested_template() {
    const std::string yaml = R"(%YAML:1.0
---
config_version: 1
mode: single
modules:
  target: checkerboard
  camera_model: pinhole_radtan_dual
  solver: ceres
  eeprom_layout: basic_v1
paths:
  images_dir: ""
  target_config: ""
target_geometry:
  planar:
    rows: 6
    cols: 9
    square_size: 0.025
solver:
  max_iterations: 500
  robust_loss: 1
  robust_loss_scale: 1
  min_focal: 1
  max_focal: 100000
  max_abs_skew: 200
  max_abs_distortion: 2
  outlier_rejection: 1
  outlier_percentile: 0.9
  outlier_threshold_floor_px: 2.5
pipeline:
  log_level: info
  debug: 0
  detection_timeout_ms: 5000
  parallel_detections: 1
  detect_workers: 8
  cache_decoded_frames: 0
  decoded_frame_cache_dir: ".cache/decoded_frames"
)";
    const auto path = writeTempFile("clean_nested.yaml", yaml);
    calib::core::CalibrationRunConfig cfg{};
    std::string err{};
    assert(calib::core::loadCalibrationRunConfigFromFile(path.string(), cfg, &err));
    const auto d = calib::core::makeDefaultCalibrationRunConfig();
    assert(cfg.targetId == d.targetId);
    assert(cfg.solver.maxIterations == d.solver.maxIterations);
}

static void test_pipeline_frame_quality_nested() {
    const std::string yaml = R"(%YAML:1.0
---
pipeline:
  frame_quality:
    min_laplacian_variance: 12.5
    min_mean_luma: 10
    max_mean_luma: 250
    clahe_enabled: 1
    clahe_clip_limit: 3.0
    clahe_tile_size: 16
  checkerboard:
    max_quad_angle_deviation_deg: 18
    max_side_length_ratio: 1.3
    max_homography_rms_px: 2.5
)";
    const auto path = writeTempFile("pipeline_fq.yaml", yaml);
    calib::core::CalibrationRunConfig cfg{};
    std::string err{};
    assert(calib::core::loadCalibrationRunConfigFromFile(path.string(), cfg, &err));
    assert(std::abs(cfg.pipeline.frameQuality.minLaplacianVariance - 12.5) < 1e-9);
    assert(std::abs(cfg.pipeline.frameQuality.minMeanLuma - 10.0) < 1e-9);
    assert(std::abs(cfg.pipeline.frameQuality.maxMeanLuma - 250.0) < 1e-9);
    assert(cfg.pipeline.frameQuality.claheEnabled);
    assert(std::abs(cfg.pipeline.frameQuality.claheClipLimit - 3.0) < 1e-9);
    assert(cfg.pipeline.frameQuality.claheTileSize == 16);
    assert(std::abs(cfg.pipeline.checkerboard.maxQuadAngleDeviationDeg - 18.0) < 1e-9);
    assert(std::abs(cfg.pipeline.checkerboard.maxSideLengthRatio - 1.3) < 1e-9);
    assert(std::abs(cfg.pipeline.checkerboard.maxHomographyRmsPx - 2.5) < 1e-9);
}

int main() {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);
    test_make_default();
    test_validate_hull_ratio_bounds();
    test_validate_compare_all_radial_terms();
    test_load_compare_all_nested();
    test_validate_bounds();
    test_validate_doe_requires_physics();
    test_load_legacy_flat();
    test_nested_overrides_flat();
    test_nested_paths_only();
    test_load_missing_file();
    test_parse_clean_nested_template();
    test_dump_roundtrip_key_fields();
    test_pipeline_frame_quality_nested();
    return 0;
}
