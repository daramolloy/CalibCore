/** @file DivisionDistortionModel.cpp @see DivisionDistortionModel.hpp */
#include "calib/models/DivisionDistortionModel.hpp"

#include <cmath>

namespace calib::models {

namespace {

double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}

} // namespace

const char *DivisionDistortionModel::id() const {
    return "division_distortion";
}

core::ModelParameterSchema DivisionDistortionModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"lambda", "unused2", "unused3", "unused4", "unused5"},
        .backwardCoefficientNames = {"lambda_inv", "unused2_inv", "unused3_inv", "unused4_inv",
                                     "unused5_inv"},
    };
}

core::Vec2 DivisionDistortionModel::project(const core::Vec3 &pointInCamera,
                                            const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const double lambda = !parameters.forwardDistortion.coefficients.empty()
                              ? parameters.forwardDistortion.coefficients[0]
                              : 0.0;

    const double xn = safeDiv(pointInCamera.x, pointInCamera.z);
    const double yn = safeDiv(pointInCamera.y, pointInCamera.z);
    const double r2 = xn * xn + yn * yn;
    const double den = 1.0 + lambda * r2;
    const double xd = safeDiv(xn, den);
    const double yd = safeDiv(yn, den);
    return {
        .x = intr.fx * xd + intr.skew * yd + intr.cx,
        .y = intr.fy * yd + intr.cy,
    };
}

core::Vec3 DivisionDistortionModel::unproject(const core::Vec2 &pixel,
                                              const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const double lambda = !parameters.forwardDistortion.coefficients.empty()
                              ? parameters.forwardDistortion.coefficients[0]
                              : 0.0;

    const double y = safeDiv(pixel.y - intr.cy, intr.fy);
    const double x = safeDiv(pixel.x - intr.cx - intr.skew * y, intr.fx);
    const double rd2 = x * x + y * y;

    double alpha = 1.0;
    if (std::abs(lambda) > 1e-18 && rd2 > 1e-24) {
        const double disc = 1.0 - 4.0 * lambda * rd2;
        if (disc >= 0.0) {
            const double s = std::sqrt(disc);
            alpha = safeDiv(1.0 - s, 2.0 * lambda * rd2);
        }
    }

    return {
        .x = alpha * x,
        .y = alpha * y,
        .z = 1.0,
    };
}

} // namespace calib::models
