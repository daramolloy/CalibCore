/** @file PinholeSymmetricRadialPolyModel.cpp @see PinholeSymmetricRadialPolyModel.hpp */
#include "calib/models/PinholeSymmetricRadialPolyModel.hpp"

#include <cmath>

namespace calib::models {

namespace {

double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}

double radialScale(double r2, const std::vector<double> &d) {
    const double r4 = r2 * r2;
    const double r6 = r4 * r2;
    const double r8 = r4 * r4;
    const double r10 = r8 * r2;
    const double c0 = d.size() > 0 ? d[0] : 0.0;
    const double c1 = d.size() > 1 ? d[1] : 0.0;
    const double c2 = d.size() > 2 ? d[2] : 0.0;
    const double c3 = d.size() > 3 ? d[3] : 0.0;
    const double c4 = d.size() > 4 ? d[4] : 0.0;
    return 1.0 + c0 * r2 + c1 * r4 + c2 * r6 + c3 * r8 + c4 * r10;
}

} // namespace

const char *PinholeSymmetricRadialPolyModel::id() const {
    return "pinhole_radial_symmetric";
}

core::ModelParameterSchema PinholeSymmetricRadialPolyModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"k2", "k4", "k6", "k8", "k10"},
        .backwardCoefficientNames = {"ik2", "ik4", "ik6", "ik8", "ik10"},
    };
}

core::Vec2 PinholeSymmetricRadialPolyModel::project(const core::Vec3 &pointInCamera,
                                                    const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &d = parameters.forwardDistortion.coefficients;

    const double xn = safeDiv(pointInCamera.x, pointInCamera.z);
    const double yn = safeDiv(pointInCamera.y, pointInCamera.z);
    const double r2 = xn * xn + yn * yn;
    const double s = radialScale(r2, d);
    return {
        .x = intr.fx * (xn * s) + intr.skew * (yn * s) + intr.cx,
        .y = intr.fy * (yn * s) + intr.cy,
    };
}

core::Vec3
PinholeSymmetricRadialPolyModel::unproject(const core::Vec2 &pixel,
                                           const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &d = parameters.forwardDistortion.coefficients;

    const double y = safeDiv(pixel.y - intr.cy, intr.fy);
    const double x = safeDiv(pixel.x - intr.cx - intr.skew * y, intr.fx);
    const double rd2 = x * x + y * y;
    if (rd2 < 1e-28) {
        return {.x = 0.0, .y = 0.0, .z = 1.0};
    }

    double lo = 1e-8;
    double hi = 100.0;
    auto f = [&](double s) { return s * radialScale(s * s * rd2, d) - 1.0; };
    double fLo = f(lo);
    double fHi = f(hi);
    while (fLo * fHi > 0.0 && hi < 1e8) {
        hi *= 2.0;
        fHi = f(hi);
    }
    if (fLo * fHi > 0.0) {
        return {.x = x, .y = y, .z = 1.0};
    }
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double fMid = f(mid);
        if (std::abs(fMid) < 1e-14) {
            lo = hi = mid;
            break;
        }
        if (fLo * fMid <= 0.0) {
            hi = mid;
            fHi = fMid;
        } else {
            lo = mid;
            fLo = fMid;
        }
    }
    const double s = 0.5 * (lo + hi);
    return {
        .x = s * x,
        .y = s * y,
        .z = 1.0,
    };
}

} // namespace calib::models
