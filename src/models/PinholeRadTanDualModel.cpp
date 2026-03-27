/** @file PinholeRadTanDualModel.cpp @see PinholeRadTanDualModel.hpp */
#include "calib/models/PinholeRadTanDualModel.hpp"

#include <cmath>

namespace calib::models {

namespace {
double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}
} // namespace

const char *PinholeRadTanDualModel::id() const {
    return "pinhole_radtan_dual";
}

core::ModelParameterSchema PinholeRadTanDualModel::schema() const {
    return {.modelId = id(),
            .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
            .forwardCoefficientNames = {"k1", "k2", "p1", "p2", "k3"},
            .backwardCoefficientNames = {"ik1", "ik2", "ip1", "ip2", "ik3"}};
}

core::Vec2 PinholeRadTanDualModel::project(const core::Vec3 &pointInCamera,
                                           const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const double xn = safeDiv(pointInCamera.x, pointInCamera.z);
    const double yn = safeDiv(pointInCamera.y, pointInCamera.z);

    double x = xn;
    double y = yn;
    const auto &d = parameters.forwardDistortion.coefficients;
    if (d.size() >= 5) {
        const double r2 = xn * xn + yn * yn;
        const double radial = 1.0 + d[0] * r2 + d[1] * r2 * r2 + d[4] * r2 * r2 * r2;
        const double xTan = 2.0 * d[2] * xn * yn + d[3] * (r2 + 2.0 * xn * xn);
        const double yTan = d[2] * (r2 + 2.0 * yn * yn) + 2.0 * d[3] * xn * yn;
        x = xn * radial + xTan;
        y = yn * radial + yTan;
    }

    return {
        .x = intr.fx * x + intr.skew * y + intr.cx,
        .y = intr.fy * y + intr.cy,
    };
}

core::Vec3 PinholeRadTanDualModel::unproject(const core::Vec2 &pixel,
                                             const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const double y = safeDiv(pixel.y - intr.cy, intr.fy);
    const double x = safeDiv(pixel.x - intr.cx - intr.skew * y, intr.fx);

    double xu = x;
    double yu = y;
    const auto &i = parameters.backwardUndistortion.coefficients;
    if (i.size() >= 5) {
        const double r2 = x * x + y * y;
        const double radial = 1.0 + i[0] * r2 + i[1] * r2 * r2 + i[4] * r2 * r2 * r2;
        const double xTan = 2.0 * i[2] * x * y + i[3] * (r2 + 2.0 * x * x);
        const double yTan = i[2] * (r2 + 2.0 * y * y) + 2.0 * i[3] * x * y;
        xu = x * radial + xTan;
        yu = y * radial + yTan;
    }

    return {.x = xu, .y = yu, .z = 1.0};
}

} // namespace calib::models
