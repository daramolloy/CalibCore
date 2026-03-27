/** @file UnifiedOmniCamModel.cpp @see UnifiedOmniCamModel.hpp */
#include "calib/models/UnifiedOmniCamModel.hpp"

#include <algorithm>
#include <cmath>

namespace calib::models {

namespace {

double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}

} // namespace

const char *UnifiedOmniCamModel::id() const {
    return "omni";
}

core::ModelParameterSchema UnifiedOmniCamModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"xi", "unused2", "unused3", "unused4", "unused5"},
        .backwardCoefficientNames = {"xi_inv", "unused2_inv", "unused3_inv", "unused4_inv",
                                     "unused5_inv"},
    };
}

core::Vec2 UnifiedOmniCamModel::project(const core::Vec3 &pointInCamera,
                                        const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const double xi = !parameters.forwardDistortion.coefficients.empty()
                          ? parameters.forwardDistortion.coefficients[0]
                          : 0.0;
    const double d =
        std::sqrt(pointInCamera.x * pointInCamera.x + pointInCamera.y * pointInCamera.y +
                  pointInCamera.z * pointInCamera.z);
    const double den = pointInCamera.z + xi * d;
    const double mx = safeDiv(pointInCamera.x, den);
    const double my = safeDiv(pointInCamera.y, den);
    return {
        .x = intr.fx * mx + intr.skew * my + intr.cx,
        .y = intr.fy * my + intr.cy,
    };
}

core::Vec3 UnifiedOmniCamModel::unproject(const core::Vec2 &pixel,
                                          const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const double xi = !parameters.forwardDistortion.coefficients.empty()
                          ? parameters.forwardDistortion.coefficients[0]
                          : 0.0;
    const double my = safeDiv(pixel.y - intr.cy, intr.fy);
    const double mx = safeDiv(pixel.x - intr.cx - intr.skew * my, intr.fx);
    const double r2 = mx * mx + my * my;
    const double term = 1.0 + (1.0 - xi * xi) * r2;
    const double sqrtTerm = std::sqrt(std::max(0.0, term));
    const double mz = safeDiv(1.0 - xi * (r2 + 1.0), xi + sqrtTerm);
    return {.x = mx, .y = my, .z = mz};
}

} // namespace calib::models
