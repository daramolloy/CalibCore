/** @file OpenCVFisheyeModel.cpp @see OpenCVFisheyeModel.hpp */
#include "calib/models/OpenCVFisheyeModel.hpp"

namespace calib::models {

const char *OpenCVFisheyeModel::id() const {
    return "opencv_fisheye";
}

core::ModelParameterSchema OpenCVFisheyeModel::schema() const {
    return {.modelId = id(),
            .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
            .forwardCoefficientNames = {"k1", "k2", "k3", "k4", "unused"},
            .backwardCoefficientNames = {"k1_inv", "k2_inv", "k3_inv", "k4_inv", "unused_inv"}};
}

} // namespace calib::models
