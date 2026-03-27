/**
 * @file ArucoGridTargetDetector.hpp
 * @brief Plain ArUco @c GridBoard (markers only, no ChArUco chessboard corners).
 */
#pragma once

#include "calib/core/interfaces/ITargetDetector.hpp"

namespace calib::targets {

class ArucoGridTargetDetector final : public core::ITargetDetector {
  public:
    /** @param markerSeparationMeters gap between adjacent marker borders (see @c
     * cv::aruco::GridBoard). */
    ArucoGridTargetDetector(int markersX, int markersY, float markerLengthMeters,
                            float markerSeparationMeters);

    const char *id() const override;
    core::CaptureRequirements captureRequirements() const override;
    core::FrameObservations detect(const cv::Mat &image, const std::string &frameId) const override;
    core::DetectionQuality evaluate(const core::ObservationSet &observations) const override;
    std::shared_ptr<core::ITargetDetector> cloneForParallelDetection() const override;

  private:
    int markersX_{};
    int markersY_{};
    float markerLengthMeters_{};
    float markerSeparationMeters_{};
};

} // namespace calib::targets
