/**
 * @file CharucoTargetDetector.hpp
 * @brief ChArUco board: chessboard + ArUco markers for partial visibility.
 */
#pragma once

#include "calib/core/interfaces/ITargetDetector.hpp"

namespace calib::targets {

class CharucoTargetDetector final : public core::ITargetDetector {
  public:
    CharucoTargetDetector(int rows, int cols, float squareSizeMeters, float markerSizeMeters);

    const char *id() const override;
    core::CaptureRequirements captureRequirements() const override;
    core::FrameObservations detect(const cv::Mat &image, const std::string &frameId) const override;
    core::DetectionQuality evaluate(const core::ObservationSet &observations) const override;
    std::shared_ptr<core::ITargetDetector> cloneForParallelDetection() const override;

  private:
    int rows_;
    int cols_;
    float squareSizeMeters_;
    float markerSizeMeters_;
};

} // namespace calib::targets
