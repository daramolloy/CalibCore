/** @file PinholeKModel.cpp @see PinholeKModel.hpp */
#include "calib/models/PinholeKModel.hpp"

#include <cmath>

namespace calib::models {

namespace {
double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}
} // namespace

const char *PinholeKModel::id() const {
    return "pinhole_k";
}

core::ModelParameterSchema PinholeKModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {},
        .backwardCoefficientNames = {},
    };
}

core::Vec2 PinholeKModel::project(const core::Vec3 &pointInCamera,
                                  const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const double xn = safeDiv(pointInCamera.x, pointInCamera.z);
    const double yn = safeDiv(pointInCamera.y, pointInCamera.z);
    return {
        .x = intr.fx * xn + intr.skew * yn + intr.cx,
        .y = intr.fy * yn + intr.cy,
    };
}

core::Vec3 PinholeKModel::unproject(const core::Vec2 &pixel,
                                    const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const double y = safeDiv(pixel.y - intr.cy, intr.fy);
    const double x = safeDiv(pixel.x - intr.cx - intr.skew * y, intr.fx);
    return {.x = x, .y = y, .z = 1.0};
}

} // namespace calib::models
