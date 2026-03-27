/** @file DoubleSphereCamModel.cpp @see DoubleSphereCamModel.hpp */
#include "calib/models/DoubleSphereCamModel.hpp"

#include <algorithm>
#include <cmath>

namespace calib::models {

namespace {

double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}

} // namespace

const char *DoubleSphereCamModel::id() const {
    return "double_sphere";
}

core::ModelParameterSchema DoubleSphereCamModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"xi", "alpha", "unused3", "unused4", "unused5"},
        .backwardCoefficientNames = {"xi_inv", "alpha_inv", "unused3_inv", "unused4_inv",
                                     "unused5_inv"},
    };
}

core::Vec2 DoubleSphereCamModel::project(const core::Vec3 &pointInCamera,
                                         const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &coeffs = parameters.forwardDistortion.coefficients;
    const double xi = coeffs.size() > 0 ? coeffs[0] : 0.0;
    const double alpha = coeffs.size() > 1 ? coeffs[1] : 0.5;
    const double d1 =
        std::sqrt(pointInCamera.x * pointInCamera.x + pointInCamera.y * pointInCamera.y +
                  pointInCamera.z * pointInCamera.z);
    const double z1 = xi * d1 + pointInCamera.z;
    const double d2 =
        std::sqrt(pointInCamera.x * pointInCamera.x + pointInCamera.y * pointInCamera.y + z1 * z1);
    const double den = alpha * d2 + (1.0 - alpha) * z1;
    const double mx = safeDiv(pointInCamera.x, den);
    const double my = safeDiv(pointInCamera.y, den);
    return {
        .x = intr.fx * mx + intr.skew * my + intr.cx,
        .y = intr.fy * my + intr.cy,
    };
}

core::Vec3 DoubleSphereCamModel::unproject(const core::Vec2 &pixel,
                                           const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &coeffs = parameters.forwardDistortion.coefficients;
    const double xi = coeffs.size() > 0 ? coeffs[0] : 0.0;
    const double alpha = coeffs.size() > 1 ? coeffs[1] : 0.5;

    const double my = safeDiv(pixel.y - intr.cy, intr.fy);
    const double mx = safeDiv(pixel.x - intr.cx - intr.skew * my, intr.fx);
    const double r2 = mx * mx + my * my;
    const double mzDen =
        alpha * std::sqrt(std::max(0.0, 1.0 - (2.0 * alpha - 1.0) * r2)) + (1.0 - alpha);
    const double mz = safeDiv(1.0 - alpha * alpha * r2, mzDen);
    const double kNum = mz * xi + std::sqrt(std::max(0.0, mz * mz + (1.0 - xi * xi) * r2));
    const double kDen = mz * mz + r2;
    const double k = safeDiv(kNum, kDen);
    return {
        .x = k * mx,
        .y = k * my,
        .z = k * mz - xi,
    };
}

} // namespace calib::models
