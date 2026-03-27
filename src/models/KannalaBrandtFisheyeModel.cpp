/** @file KannalaBrandtFisheyeModel.cpp @see KannalaBrandtFisheyeModel.hpp */
#include "calib/models/KannalaBrandtFisheyeModel.hpp"

#include <algorithm>
#include <cmath>

namespace calib::models {

namespace {

double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}

double thetaDFromTheta(double theta, const std::vector<double> &k) {
    const double t2 = theta * theta;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    const double t8 = t4 * t4;
    const double k1 = k.size() > 0 ? k[0] : 0.0;
    const double k2 = k.size() > 1 ? k[1] : 0.0;
    const double k3 = k.size() > 2 ? k[2] : 0.0;
    const double k4 = k.size() > 3 ? k[3] : 0.0;
    return theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8);
}

double solveThetaFromThetaD(double thetaD, const std::vector<double> &k) {
    if (thetaD <= 0.0) {
        return 0.0;
    }
    constexpr double kMax = 1.57079632679489661923;
    double lo = 0.0;
    double hi = kMax;
    double fLo = thetaDFromTheta(lo, k) - thetaD;
    double fHi = thetaDFromTheta(hi, k) - thetaD;
    if (fLo * fHi > 0.0) {
        return std::min(thetaD, kMax);
    }
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double fMid = thetaDFromTheta(mid, k) - thetaD;
        if (std::abs(fMid) < 1e-14) {
            return mid;
        }
        if (fLo * fMid <= 0.0) {
            hi = mid;
            fHi = fMid;
        } else {
            lo = mid;
            fLo = fMid;
        }
    }
    return 0.5 * (lo + hi);
}

} // namespace

const char *KannalaBrandtFisheyeModel::id() const {
    return "kannala_brandt_fisheye";
}

core::ModelParameterSchema KannalaBrandtFisheyeModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"k1", "k2", "k3", "k4", "unused"},
        .backwardCoefficientNames = {"k1_inv", "k2_inv", "k3_inv", "k4_inv", "unused_inv"},
    };
}

core::Vec2 KannalaBrandtFisheyeModel::project(const core::Vec3 &pointInCamera,
                                              const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &d = parameters.forwardDistortion.coefficients;

    const double xn = safeDiv(pointInCamera.x, pointInCamera.z);
    const double yn = safeDiv(pointInCamera.y, pointInCamera.z);
    const double r = std::sqrt(xn * xn + yn * yn);
    if (r < 1e-14) {
        return {
            .x = intr.fx * xn + intr.skew * yn + intr.cx,
            .y = intr.fy * yn + intr.cy,
        };
    }
    const double theta = std::atan(r);
    const double thetaD = thetaDFromTheta(theta, d);
    const double scale = safeDiv(thetaD, r);
    const double xd = xn * scale;
    const double yd = yn * scale;
    return {
        .x = intr.fx * xd + intr.skew * yd + intr.cx,
        .y = intr.fy * yd + intr.cy,
    };
}

core::Vec3 KannalaBrandtFisheyeModel::unproject(const core::Vec2 &pixel,
                                                const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &d = parameters.forwardDistortion.coefficients;

    const double y = safeDiv(pixel.y - intr.cy, intr.fy);
    const double x = safeDiv(pixel.x - intr.cx - intr.skew * y, intr.fx);
    const double rd = std::sqrt(x * x + y * y);
    if (rd < 1e-14) {
        return {.x = 0.0, .y = 0.0, .z = 1.0};
    }
    const double theta = solveThetaFromThetaD(rd, d);
    const double tanTheta = std::tan(theta);
    const double scale = safeDiv(tanTheta, rd);
    return {
        .x = x * scale,
        .y = y * scale,
        .z = 1.0,
    };
}

} // namespace calib::models
