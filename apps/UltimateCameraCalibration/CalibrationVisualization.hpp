/**
 * @file CalibrationVisualization.hpp
 * @brief Debug overlays and diagnostic charts for @c CalibCore (--debug).
 */
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "calib/core/Types.hpp"

namespace calib::core {
class ICameraModel;
}

namespace calib::app::viz {

/** Per-frame PNG overlays (target-specific grid + residual vectors + legend), density heatmap,
 * charts. */
void writeVisualizationArtifacts(const std::string &vizDir,
                                 const std::vector<std::pair<std::string, cv::Mat>> &frames,
                                 const std::vector<calib::core::FrameObservations> &detections,
                                 const calib::core::DetectionQuality &quality, int expectedPerFrame,
                                 const calib::core::CalibrationResult &result,
                                 const std::shared_ptr<calib::core::ICameraModel> &cameraModel,
                                 const std::string &targetId, int gridRows = 0, int gridCols = 0);

} // namespace calib::app::viz
