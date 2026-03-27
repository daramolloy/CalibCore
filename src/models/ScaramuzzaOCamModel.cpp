/** @file ScaramuzzaOCamModel.cpp @see ScaramuzzaOCamModel.hpp */
#include "calib/models/ScaramuzzaOCamModel.hpp"

#include <cmath>

namespace calib::models {

namespace {

double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}

double thetaToRho(double theta, const std::vector<double> &coeffs) {
    // OCam-style odd polynomial in theta with identity leading term:
    // rho = theta + c0*theta^3 + c1*theta^5 + ...
    double rho = theta;
    double thetaPow = theta * theta * theta;
    for (double c : coeffs) {
        rho += c * thetaPow;
        thetaPow *= theta * theta;
    }
    return rho;
}

double rhoToTheta(double rho, const std::vector<double> &coeffs) {
    if (rho <= 0.0) {
        return 0.0;
    }
    double lo = 0.0;
    double hi = 3.14159265358979323846;
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (thetaToRho(mid, coeffs) > rho) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return 0.5 * (lo + hi);
}

} // namespace

const char *ScaramuzzaOCamModel::id() const {
    return "scaramuzza_ocam";
}

core::ModelParameterSchema ScaramuzzaOCamModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"c3", "c5", "c7", "c9", "c11"},
        .backwardCoefficientNames = {"ic3", "ic5", "ic7", "ic9", "ic11"},
    };
}

core::Vec2 ScaramuzzaOCamModel::project(const core::Vec3 &pointInCamera,
                                        const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &a = parameters.forwardDistortion.coefficients;
    const double chi =
        std::sqrt(pointInCamera.x * pointInCamera.x + pointInCamera.y * pointInCamera.y);
    const double theta = std::atan2(chi, pointInCamera.z);
    const double rho = thetaToRho(theta, a);
    const double scale = safeDiv(rho, chi);
    const double x = pointInCamera.x * scale;
    const double y = pointInCamera.y * scale;
    return {
        .x = intr.fx * x + intr.skew * y + intr.cx,
        .y = intr.fy * y + intr.cy,
    };
}

core::Vec3 ScaramuzzaOCamModel::unproject(const core::Vec2 &pixel,
                                          const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &a = parameters.forwardDistortion.coefficients;
    const double y = safeDiv(pixel.y - intr.cy, intr.fy);
    const double x = safeDiv(pixel.x - intr.cx - intr.skew * y, intr.fx);
    const double rho = std::sqrt(x * x + y * y);
    const double theta = rhoToTheta(rho, a);
    const double xy = std::sin(theta);
    const double z = std::cos(theta);
    const double scale = safeDiv(xy, rho);
    return {.x = x * scale, .y = y * scale, .z = z};
}

} // namespace calib::models
