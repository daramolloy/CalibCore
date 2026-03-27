/**
 * @file AppShared.hpp
 * @brief Shared helpers for the calibration application (load frames, JSON, target config, console
 * summary).
 */
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/core/persistence.hpp>

#include "calib/core/Types.hpp"

namespace calib::core {
struct CalibrationResult;
struct CalibrationRunConfig;
struct FrameObservations;
class ICameraModel;
struct TargetFactoryOptions;
} // namespace calib::core

namespace calib::app {

bool readOptionalFloat(const cv::FileNode &node, const char *key, float &outValue);
bool readOptionalInt(const cv::FileNode &node, const char *key, int &outValue);

bool applyTargetConfigFile(const std::string &path, const std::string &targetId,
                           calib::core::TargetFactoryOptions &options);

std::vector<std::pair<std::string, cv::Mat>>
loadFrames(const std::string &imagesDir, bool cacheDecodedFrames, const std::string &cacheDir);

/** Loads one image; frame id is the filename component of @p imagePath. */
std::optional<std::pair<std::string, cv::Mat>> loadSingleImage(const std::string &imagePath);

/** Metadata + timing for extended stdout / JSON. */
struct CalibrationRunReport {
    const calib::core::CalibrationRunConfig *cfg = nullptr;
    std::string inputDescription{};
    calib::core::DetectionQuality detectionQuality{};
    calib::core::CaptureRequirements captureRequirements{};
    std::chrono::system_clock::time_point wallStart{};
    std::chrono::system_clock::time_point wallEnd{};
    std::unordered_map<std::string, double> stageMs{};
    int imageWidth = 0;
    int imageHeight = 0;
    bool imageSizeMixed = false;
    std::optional<std::string> compareAllBestModelId{};
    int apriltagLayoutColumnsUsed = 0;
    std::size_t uniqueAprilTagCount = 0;
    std::string applicationVersion{};
    std::string gitCommitHash{};
};

/** Rich JSON for factory/MES (mirrors extended console report). */
std::string toJsonCalibrationReport(
    const CalibrationRunReport &report, const calib::core::CalibrationResult &result,
    const calib::core::ReprojectionErrorDistribution *dist,
    const calib::core::RectilinearFovDegrees *fovDeg, const std::string &fovNote,
    const calib::core::SolverOptions &solverOpts, std::size_t frameCountLoaded,
    const std::optional<std::uint32_t> &eepromCrc32, std::size_t eepromBytesWritten);

calib::core::ParameterBlock makeInitialParameters(const calib::core::ICameraModel &model,
                                                  int initialWidth, int initialHeight);

/** When @p forwardDistortionTermCount is set and @p model is @c radial_poly_cam, uses that many
 * forward (and matching backward) coefficients. */
calib::core::ParameterBlock
makeInitialParameters(const calib::core::ICameraModel &model, int initialWidth, int initialHeight,
                      std::optional<std::size_t> forwardDistortionTermCount);

void remapAprilTagGeometry(std::vector<calib::core::FrameObservations> &frames, float tagSizeMeters,
                           float tagSpacingMeters, int layoutColumns);

std::size_t countUniqueAprilTags(const std::vector<calib::core::FrameObservations> &frames);

/**
 * Validates run config (solver bounds, pipeline scale, module ids). Does not require @c imagesDir.
 * @return false if invalid (messages written to @p err).
 */
bool validateCalibrationRunConfig(const calib::core::CalibrationRunConfig &options,
                                  std::ostream &err);

void printCalibrationReportFull(
    const CalibrationRunReport &report, const calib::core::CalibrationResult &result,
    const calib::core::ICameraModel *modelForSchema,
    const calib::core::ReprojectionErrorDistribution *dist,
    const calib::core::RectilinearFovDegrees *fovDeg, const std::string &fovNote,
    const calib::core::SolverOptions &solverOpts, std::size_t frameCountLoaded,
    const std::optional<std::uint32_t> &eepromCrc32, std::size_t eepromBytesWritten);

} // namespace calib::app
