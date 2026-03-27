/**
 * @file test_core_smoke.cpp
 * @brief Smoke tests for @c PinholeRadTanDualModel and @c RadialPolyCamModel project/unproject at
 * optical axis.
 */
#include <cassert>
#include <cmath>

#include "calib/models/PinholeRadTanDualModel.hpp"
#include "calib/models/RadialPolyCamModel.hpp"

int main() {
    calib::models::PinholeRadTanDualModel model{};
    calib::core::ParameterBlock params{};
    params.intrinsics = {.fx = 1000.0, .fy = 1000.0, .cx = 640.0, .cy = 360.0, .skew = 0.0};
    params.forwardDistortion = {.name = "radtan5", .coefficients = {0.0, 0.0, 0.0, 0.0, 0.0}};
    params.backwardUndistortion = {.name = "radtan5_inv",
                                   .coefficients = {0.0, 0.0, 0.0, 0.0, 0.0}};

    const calib::core::Vec3 p3{0.0, 0.0, 1.0};
    const auto px = model.project(p3, params);
    assert(px.x == 640.0);
    assert(px.y == 360.0);

    const auto ray = model.unproject(px, params);
    assert(ray.z == 1.0);

    calib::models::RadialPolyCamModel radial{};
    calib::core::ParameterBlock radialParams{};
    radialParams.intrinsics = {.fx = 500.0, .fy = 500.0, .cx = 320.0, .cy = 240.0, .skew = 0.0};
    radialParams.forwardDistortion = {.name = "poly_theta",
                                      .coefficients = {1.0, 0.0, 0.0, 0.0, 0.0}};
    const calib::core::Vec3 axisPoint{0.0, 0.0, 1.0};
    const auto radialPx = radial.project(axisPoint, radialParams);
    assert(radialPx.x == 320.0);
    assert(radialPx.y == 240.0);
    const auto radialRay = radial.unproject(radialPx, radialParams);
    assert(std::abs(radialRay.x) < 1e-9);
    assert(std::abs(radialRay.y) < 1e-9);
    assert(std::abs(radialRay.z - 1.0) < 1e-9);
    return 0;
}
