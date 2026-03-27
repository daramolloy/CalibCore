/**
 * @file AsymmetricCircleGridTargetDetector.hpp
 * @brief Asymmetric circle grid (@c CALIB_CB_ASYMMETRIC_GRID) for calibration targets.
 */
#pragma once

#include "calib/core/interfaces/ITargetDetector.hpp"

namespace calib::targets {

class AsymmetricCircleGridTargetDetector final : public core::ITargetDetector {
  public:
    AsymmetricCircleGridTargetDetector(int rows, int cols, float spacingMeters,
                                       bool skipInternalClaheFallback = false);

    const char *id() const override;
    core::CaptureRequirements captureRequirements() const override;
    core::FrameObservations detect(const cv::Mat &image, const std::string &frameId) const override;
    core::DetectionQuality evaluate(const core::ObservationSet &observations) const override;
    std::shared_ptr<core::ITargetDetector> cloneForParallelDetection() const override;

  private:
    int rows_{};
    int cols_{};
    float spacingMeters_{};
    bool skipInternalClaheFallback_{false};
};

} // namespace calib::targets
