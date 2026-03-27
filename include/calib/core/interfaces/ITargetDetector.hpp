/**
 * @file ITargetDetector.hpp
 * @brief Abstract calibration target detector (checkerboard, AprilTag, etc.).
 */
#pragma once

#include <memory>

#include <opencv2/core/mat.hpp>

#include "calib/core/Types.hpp"

namespace calib::core {

/**
 * Detects fiducial geometry in each frame and scores whether the observation set is usable for
 * calibration.
 */
class ITargetDetector {
  public:
    virtual ~ITargetDetector() = default;

    virtual const char *id() const = 0;
    virtual CaptureRequirements captureRequirements() const = 0;

    virtual FrameObservations detect(const cv::Mat &image, const std::string &frameId) const = 0;

    /** Gate before solving (e.g. no usable detections); frame count is advisory only. */
    virtual DetectionQuality evaluate(const ObservationSet &observations) const = 0;

    /** Fresh instance with identical parameters; parallel detection uses one clone per worker
     * thread. */
    virtual std::shared_ptr<ITargetDetector> cloneForParallelDetection() const = 0;
};

} // namespace calib::core
