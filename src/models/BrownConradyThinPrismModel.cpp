/** @file BrownConradyThinPrismModel.cpp @see BrownConradyThinPrismModel.hpp */
#include "calib/models/BrownConradyThinPrismModel.hpp"

#include <cmath>

namespace calib::models {

namespace {
double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}
} // namespace

const char *BrownConradyThinPrismModel::id() const {
    return "brown_conrady_thin_prism";
}

core::ModelParameterSchema BrownConradyThinPrismModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"k1", "k2", "p1", "p2", "k3", "s1", "s2", "s3", "s4"},
        .backwardCoefficientNames = {"ik1", "ik2", "ip1", "ip2", "ik3", "is1", "is2", "is3", "is4"},
    };
}

core::Vec2 BrownConradyThinPrismModel::project(const core::Vec3 &pointInCamera,
                                               const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &d = parameters.forwardDistortion.coefficients;
    const double k1 = d.size() > 0 ? d[0] : 0.0;
    const double k2 = d.size() > 1 ? d[1] : 0.0;
    const double p1 = d.size() > 2 ? d[2] : 0.0;
    const double p2 = d.size() > 3 ? d[3] : 0.0;
    const double k3 = d.size() > 4 ? d[4] : 0.0;
    const double s1 = d.size() > 5 ? d[5] : 0.0;
    const double s2 = d.size() > 6 ? d[6] : 0.0;
    const double s3 = d.size() > 7 ? d[7] : 0.0;
    const double s4 = d.size() > 8 ? d[8] : 0.0;

    const double xn = safeDiv(pointInCamera.x, pointInCamera.z);
    const double yn = safeDiv(pointInCamera.y, pointInCamera.z);
    const double r2 = xn * xn + yn * yn;
    const double radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    const double xTan = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
    const double yTan = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
    const double xPrism = s1 * r2 + s2 * r2 * r2;
    const double yPrism = s3 * r2 + s4 * r2 * r2;
    const double xd = xn * radial + xTan + xPrism;
    const double yd = yn * radial + yTan + yPrism;
    return {
        .x = intr.fx * xd + intr.skew * yd + intr.cx,
        .y = intr.fy * yd + intr.cy,
    };
}

core::Vec3 BrownConradyThinPrismModel::unproject(const core::Vec2 &pixel,
                                                 const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &d = parameters.forwardDistortion.coefficients;
    const double k1 = d.size() > 0 ? d[0] : 0.0;
    const double k2 = d.size() > 1 ? d[1] : 0.0;
    const double p1 = d.size() > 2 ? d[2] : 0.0;
    const double p2 = d.size() > 3 ? d[3] : 0.0;
    const double k3 = d.size() > 4 ? d[4] : 0.0;
    const double s1 = d.size() > 5 ? d[5] : 0.0;
    const double s2 = d.size() > 6 ? d[6] : 0.0;
    const double s3 = d.size() > 7 ? d[7] : 0.0;
    const double s4 = d.size() > 8 ? d[8] : 0.0;

    const double yd = safeDiv(pixel.y - intr.cy, intr.fy);
    const double xd = safeDiv(pixel.x - intr.cx - intr.skew * yd, intr.fx);
    double x = xd;
    double y = yd;
    for (int i = 0; i < 8; ++i) {
        const double r2 = x * x + y * y;
        const double radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
        const double xTan = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        const double yTan = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        const double xPrism = s1 * r2 + s2 * r2 * r2;
        const double yPrism = s3 * r2 + s4 * r2 * r2;
        x = safeDiv(xd - xTan - xPrism, radial);
        y = safeDiv(yd - yTan - yPrism, radial);
    }
    return {.x = x, .y = y, .z = 1.0};
}

} // namespace calib::models
