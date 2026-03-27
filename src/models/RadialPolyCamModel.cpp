/** @file RadialPolyCamModel.cpp @see RadialPolyCamModel.hpp */
#include "calib/models/RadialPolyCamModel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace calib::models {

namespace {

double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}

double thetaToRho(double theta, const std::vector<double> &coeffs) {
    if (coeffs.empty()) {
        return theta;
    }
    double rho = 0.0;
    double thetaPow = theta;
    for (double c : coeffs) {
        rho += c * thetaPow;
        thetaPow *= theta;
    }
    return rho;
}

double rhoToTheta(double rho, const std::vector<double> &coeffs) {
    if (rho <= 0.0) {
        return 0.0;
    }
    if (coeffs.empty()) {
        return rho;
    }

    constexpr double kMaxTheta = 3.14159265358979323846;
    double lo = 0.0;
    double hi = kMaxTheta;
    double fLo = thetaToRho(lo, coeffs) - rho;
    double fHi = thetaToRho(hi, coeffs) - rho;
    if (fLo * fHi > 0.0) {
        // Fallback to clamped identity if the polynomial is not bracketing.
        return std::clamp(rho, 0.0, kMaxTheta);
    }

    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double fMid = thetaToRho(mid, coeffs) - rho;
        if (std::abs(fMid) < 1e-12) {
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

const char *RadialPolyCamModel::id() const {
    return "radial_poly_cam";
}

core::ModelParameterSchema RadialPolyCamModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"a1", "a2", "a3", "a4", "a5"},
        .backwardCoefficientNames = {"a1_inv", "a2_inv", "a3_inv", "a4_inv", "a5_inv"},
    };
}

core::Vec2 RadialPolyCamModel::project(const core::Vec3 &pointInCamera,
                                       const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &coeffs = parameters.forwardDistortion.coefficients;

    const double chi =
        std::sqrt(pointInCamera.x * pointInCamera.x + pointInCamera.y * pointInCamera.y);
    if (chi < 1e-12 && std::abs(pointInCamera.z) < 1e-12) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {.x = nan, .y = nan};
    }

    const double theta = std::atan2(chi, pointInCamera.z);
    const double rho = thetaToRho(theta, coeffs);
    const double scale = safeDiv(rho, chi);
    const double lensX = pointInCamera.x * scale;
    const double lensY = pointInCamera.y * scale;

    return {
        .x = intr.fx * lensX + intr.skew * lensY + intr.cx,
        .y = intr.fy * lensY + intr.cy,
    };
}

core::Vec3 RadialPolyCamModel::unproject(const core::Vec2 &pixel,
                                         const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &coeffs = parameters.forwardDistortion.coefficients;

    const double lensY = safeDiv(pixel.y - intr.cy, intr.fy);
    const double lensX = safeDiv(pixel.x - intr.cx - intr.skew * lensY, intr.fx);
    const double rho = std::sqrt(lensX * lensX + lensY * lensY);
    const double theta = rhoToTheta(rho, coeffs);

    const double chi = std::sin(theta);
    const double z = std::cos(theta);
    const double scale = safeDiv(chi, rho);
    return {
        .x = lensX * scale,
        .y = lensY * scale,
        .z = z,
    };
}

} // namespace calib::models
