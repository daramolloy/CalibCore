/**
 * @file AprilTagTargetDetector.hpp
 * @brief AprilTag grid detection using OpenCV ArUco; geometry from tag size and layout.
 */
#pragma once

#include "calib/core/interfaces/ITargetDetector.hpp"

namespace calib::targets {

class AprilTagTargetDetector final : public core::ITargetDetector {
  public:
    AprilTagTargetDetector(float tagSizeMeters, float tagSpacingMeters, int layoutColumns,
                           int layoutRows);

    const char *id() const override;
    core::CaptureRequirements captureRequirements() const override;
    core::FrameObservations detect(const cv::Mat &image, const std::string &frameId) const override;
    core::DetectionQuality evaluate(const core::ObservationSet &observations) const override;
    std::shared_ptr<core::ITargetDetector> cloneForParallelDetection() const override;

  private:
    float tagSizeMeters_;
    float tagSpacingMeters_;
    int layoutColumns_;
    int layoutRows_;
};

} // namespace calib::targets
