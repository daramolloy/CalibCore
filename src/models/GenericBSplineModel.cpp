/** @file GenericBSplineModel.cpp @see GenericBSplineModel.hpp */
#include "calib/models/GenericBSplineModel.hpp"

#include <cmath>

namespace calib::models {

namespace {

double safeDiv(double num, double den) {
    return std::abs(den) < 1e-12 ? 0.0 : (num / den);
}

core::Vec2 bilinearWarp(const core::Vec2 &n, const std::vector<double> &c) {
    const double u = (n.x + 1.0) * 0.5;
    const double v = (n.y + 1.0) * 0.5;
    const double w00 = (1.0 - u) * (1.0 - v);
    const double w10 = u * (1.0 - v);
    const double w01 = (1.0 - u) * v;
    const double w11 = u * v;
    const double dx00 = c.size() > 0 ? c[0] : 0.0;
    const double dy00 = c.size() > 1 ? c[1] : 0.0;
    const double dx10 = c.size() > 2 ? c[2] : 0.0;
    const double dy10 = c.size() > 3 ? c[3] : 0.0;
    const double dx01 = c.size() > 4 ? c[4] : 0.0;
    const double dy01 = c.size() > 5 ? c[5] : 0.0;
    const double dx11 = c.size() > 6 ? c[6] : 0.0;
    const double dy11 = c.size() > 7 ? c[7] : 0.0;
    const double dx = w00 * dx00 + w10 * dx10 + w01 * dx01 + w11 * dx11;
    const double dy = w00 * dy00 + w10 * dy10 + w01 * dy01 + w11 * dy11;
    return {.x = n.x + dx, .y = n.y + dy};
}

} // namespace

const char *GenericBSplineModel::id() const {
    return "generic_bspline";
}

core::ModelParameterSchema GenericBSplineModel::schema() const {
    return {
        .modelId = id(),
        .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"},
        .forwardCoefficientNames = {"dx00", "dy00", "dx10", "dy10", "dx01", "dy01", "dx11", "dy11"},
        .backwardCoefficientNames = {"idx00", "idy00", "idx10", "idy10", "idx01", "idy01", "idx11",
                                     "idy11"},
    };
}

core::Vec2 GenericBSplineModel::project(const core::Vec3 &pointInCamera,
                                        const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &c = parameters.forwardDistortion.coefficients;
    const core::Vec2 n{
        .x = safeDiv(pointInCamera.x, pointInCamera.z),
        .y = safeDiv(pointInCamera.y, pointInCamera.z),
    };
    const core::Vec2 w = bilinearWarp(n, c);
    return {
        .x = intr.fx * w.x + intr.skew * w.y + intr.cx,
        .y = intr.fy * w.y + intr.cy,
    };
}

core::Vec3 GenericBSplineModel::unproject(const core::Vec2 &pixel,
                                          const core::ParameterBlock &parameters) const {
    const auto &intr = parameters.intrinsics;
    const auto &c = parameters.forwardDistortion.coefficients;
    const double yd = safeDiv(pixel.y - intr.cy, intr.fy);
    const double xd = safeDiv(pixel.x - intr.cx - intr.skew * yd, intr.fx);
    core::Vec2 n{.x = xd, .y = yd};
    for (int i = 0; i < 10; ++i) {
        const core::Vec2 w = bilinearWarp(n, c);
        n.x += (xd - w.x);
        n.y += (yd - w.y);
    }
    return {.x = n.x, .y = n.y, .z = 1.0};
}

} // namespace calib::models
