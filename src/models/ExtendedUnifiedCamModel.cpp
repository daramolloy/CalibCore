/** @file ExtendedUnifiedCamModel.cpp @see ExtendedUnifiedCamModel.hpp */
#include "calib/models/ExtendedUnifiedCamModel.hpp"

#include <algorithm>
#include <cmath>

namespace calib::models {

namespace {

double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}

} // namespace

const char *ExtendedUnifiedCamModel::id() const {
    return "eucm";
}

core::ModelParameterSchema ExtendedUnifiedCamModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"alpha", "beta", "unused3", "unused4", "unused5"},
        .backwardCoefficientNames = {"alpha_inv", "beta_inv", "unused3_inv", "unused4_inv",
                                     "unused5_inv"},
    };
}

core::Vec2 ExtendedUnifiedCamModel::project(const core::Vec3 &pointInCamera,
                                            const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &coeffs = parameters.forwardDistortion.coefficients;
    const double alpha = coeffs.size() > 0 ? coeffs[0] : 0.5;
    const double beta = coeffs.size() > 1 ? coeffs[1] : 1.0;

    const double d =
        std::sqrt(beta * (pointInCamera.x * pointInCamera.x + pointInCamera.y * pointInCamera.y) +
                  pointInCamera.z * pointInCamera.z);
    const double den = alpha * d + (1.0 - alpha) * pointInCamera.z;
    const double mx = safeDiv(pointInCamera.x, den);
    const double my = safeDiv(pointInCamera.y, den);
    return {
        .x = intr.fx * mx + intr.skew * my + intr.cx,
        .y = intr.fy * my + intr.cy,
    };
}

core::Vec3 ExtendedUnifiedCamModel::unproject(const core::Vec2 &pixel,
                                              const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &coeffs = parameters.forwardDistortion.coefficients;
    const double alpha = coeffs.size() > 0 ? coeffs[0] : 0.5;
    const double beta = coeffs.size() > 1 ? coeffs[1] : 1.0;

    const double my = safeDiv(pixel.y - intr.cy, intr.fy);
    const double mx = safeDiv(pixel.x - intr.cx - intr.skew * my, intr.fx);
    const double r2 = mx * mx + my * my;
    const double gamma = 1.0 - (2.0 * alpha - 1.0) * r2;
    const double mzDen = alpha * std::sqrt(std::max(0.0, gamma)) + (1.0 - alpha);
    const double mz = safeDiv(1.0 - beta * alpha * alpha * r2, mzDen);
    return {
        .x = mx,
        .y = my,
        .z = mz,
    };
}

} // namespace calib::models
