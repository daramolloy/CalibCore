/**
 * @file DetectionPipeline.hpp
 * @brief Parallel target detection with optional frame-quality filter and per-frame timeout.
 *
 * This is the shared implementation used by the main application and @ref CalibrationOrchestrator
 * so the library pipeline matches the executable (see @c docs/configuration_layers.md).
 */
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "calib/core/CalibrationRunConfig.hpp"
#include "calib/core/Types.hpp"
#include "calib/core/interfaces/ITargetDetector.hpp"

namespace calib::core {

/**
 * Runs @c detector->detect on a worker thread; returns nullopt if @p timeoutMs elapses first.
 */
std::optional<FrameObservations> detectWithTimeout(const std::shared_ptr<ITargetDetector> &detector,
                                                   const cv::Mat &image, const std::string &frameId,
                                                   int timeoutMs);

/**
 * Full detection pass: frame-quality gate, CLAHE, timeout, optional parallel workers. Each worker
 * uses @ref ITargetDetector::cloneForParallelDetection so @c detect is never run concurrently on
 * the same instance (OpenCV target code is not reliably re-entrant on one object).
 * @param outResults size matches @p frames; @c nullopt when that frame’s detection timed out.
 * @return empty optional on success (timeouts are recorded per frame only; they do not fail the
 * call).
 */
std::optional<std::string>
runParallelTargetDetection(const std::shared_ptr<ITargetDetector> &detector,
                           const std::vector<std::pair<std::string, cv::Mat>> &frames,
                           const PipelineSettings &pipeline,
                           std::vector<std::optional<FrameObservations>> &outResults);

/**
 * If at least one frame has detections but fewer than @c detector->captureRequirements().minFrames,
 * logs a warning (solve still proceeds when @ref ITargetDetector::evaluate allows it).
 */
void warnIfBelowRecommendedFrameCount(const ITargetDetector &detector, const ObservationSet &obs);

/**
 * Post-detection gate: convex hull of each frame's 2D points vs image area.
 * @param minHullAreaRatio in (0, 1]; values <= 0 disable the check (returns nullopt).
 * @return nullopt if pass or disabled; otherwise a reason string (use as DetectionQuality.reason).
 */
std::optional<std::string> evaluateDetectionHullImageCoverage(const ObservationSet &observations,
                                                              double minHullAreaRatio);

} // namespace calib::core
