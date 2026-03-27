/**
 * @file CheckerboardTargetDetector.hpp
 * @brief Chessboard corners via @c findChessboardCornersSB with classic fallback.
 */
#pragma once

#include "calib/core/interfaces/ITargetDetector.hpp"

namespace calib::targets {

/** Optional geometry gates after a full grid is found (defaults = disabled). */
struct CheckerboardDetectionPolicy {
    double maxQuadAngleDeviationDeg{0.0};
    double maxSideLengthRatio{0.0};
    double maxHomographyRmsPx{0.0};
};

/** Inner corner count is @c Size(cols, rows) per OpenCV (width × height of the grid). */
class CheckerboardTargetDetector final : public core::ITargetDetector {
  public:
    CheckerboardTargetDetector(int rows, int cols, float squareSizeMeters,
                               CheckerboardDetectionPolicy policy = {});

    const char *id() const override;
    core::CaptureRequirements captureRequirements() const override;
    core::FrameObservations detect(const cv::Mat &image, const std::string &frameId) const override;
    core::DetectionQuality evaluate(const core::ObservationSet &observations) const override;
    std::shared_ptr<core::ITargetDetector> cloneForParallelDetection() const override;

  private:
    int rows_;
    int cols_;
    float squareSizeMeters_;
    CheckerboardDetectionPolicy policy_;
};

} // namespace calib::targets
