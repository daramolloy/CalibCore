/**
 * @file test_ceres_solver.cpp
 * @brief @ref calib::solvers::CeresSolver guard rails: missing projection, insufficient frames, DoE
 * single-frame.
 */
#include <cassert>
#include <cmath>
#include <string>

#include "calib/solvers/CeresSolver.hpp"

int main() {
    using namespace calib::core;

    calib::solvers::CeresSolver solver{};
    assert(std::string(solver.id()) == "ceres");

    // Invalid adapter path.
    CalibrationProblem problem{};
    SolverOptions options{};
    ProjectionModelAdapter invalidAdapter{};
    const auto invalidResult = solver.solve(problem, invalidAdapter, options);
    assert(!invalidResult.converged);
    assert(invalidResult.solverSummary.find("callback is not set") != std::string::npos);

    // Insufficient observations path with a valid projection callback.
    problem.observations.frames.clear();
    problem.initialParameters.cameraModelId = "synthetic";
    ProjectionModelAdapter adapter{};
    adapter.modelId = "synthetic_pinhole";
    adapter.project = [](const Vec3 &pointInCamera, const ParameterBlock &) {
        return Vec2{.x = pointInCamera.x, .y = pointInCamera.y};
    };
    const auto solved = solver.solve(problem, adapter, options);
    assert(!solved.converged);
    assert(solved.solverSummary.find("Insufficient observations") != std::string::npos);

    // DoE path accepts single-frame observations (rotation-only solve).
    problem.observations.targetType = "doe";
    problem.observations.frames.clear();
    FrameObservations frame{};
    frame.frameId = "doe_frame_0";
    frame.imageWidth = 1280;
    frame.imageHeight = 800;
    frame.keypoints.push_back({.pointId = 0,
                               .pixel = {.x = 620.0, .y = 390.0},
                               .pointInTarget = {.x = -0.01, .y = -0.01, .z = 1.0}});
    frame.keypoints.push_back({.pointId = 1,
                               .pixel = {.x = 660.0, .y = 392.0},
                               .pointInTarget = {.x = 0.01, .y = -0.01, .z = 1.0}});
    frame.keypoints.push_back({.pointId = 2,
                               .pixel = {.x = 622.0, .y = 430.0},
                               .pointInTarget = {.x = -0.01, .y = 0.01, .z = 1.0}});
    frame.keypoints.push_back({.pointId = 3,
                               .pixel = {.x = 662.0, .y = 432.0},
                               .pointInTarget = {.x = 0.01, .y = 0.01, .z = 1.0}});
    problem.observations.frames.push_back(frame);
    const auto doeSolved = solver.solve(problem, adapter, options);
    assert(doeSolved.solverSummary.find("Insufficient observations") == std::string::npos);
    assert(!doeSolved.intrinsicUncertainty.valid);

    SolverOptions withCov = options;
    withCov.computeIntrinsicCovariance = true;
    const auto doeWithCov = solver.solve(problem, adapter, withCov);
    assert(doeWithCov.intrinsicUncertainty.valid ||
           !doeWithCov.intrinsicUncertainty.failureReason.empty());

    return 0;
}
