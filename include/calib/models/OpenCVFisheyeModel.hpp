/**
 * @file OpenCVFisheyeModel.hpp
 * @brief OpenCV @c cv::fisheye equidistant model (polynomial in θ); same projection as @ref
 * KannalaBrandtFisheyeModel.
 */
#pragma once

#include "calib/models/KannalaBrandtFisheyeModel.hpp"

namespace calib::models {

/** Distortion vector layout matches OpenCV: @c k1…k4 (5th slot reserved / unused). */
class OpenCVFisheyeModel : public KannalaBrandtFisheyeModel {
  public:
    const char *id() const override;
    core::ModelParameterSchema schema() const override;
};

} // namespace calib::models
