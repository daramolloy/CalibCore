/**
 * @file test_model_reliability.cpp
 * @brief For every registered camera model: project/unproject consistency, edge finiteness,
 * synthetic Ceres smoke.
 */
#include <cassert>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "calib/core/ModuleFactory.hpp"
#include "calib/solvers/CeresSolver.hpp"

namespace {

bool isFinite(const calib::core::Vec2 &v) {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

bool isFinite(const calib::core::Vec3 &v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

double norm(const calib::core::Vec3 &v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

calib::core::Vec3 normalize(const calib::core::Vec3 &v) {
    const double n = norm(v);
    if (n <= 1e-12) {
        return calib::core::Vec3{0.0, 0.0, 1.0};
    }
    return calib::core::Vec3{v.x / n, v.y / n, v.z / n};
}

double dot(const calib::core::Vec3 &a, const calib::core::Vec3 &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

calib::core::ParameterBlock makeBaselineParams(const calib::core::ICameraModel &model) {
    calib::core::ParameterBlock params{};
    params.cameraModelId = model.id();
    params.intrinsics.fx = 800.0;
    params.intrinsics.fy = 810.0;
    params.intrinsics.cx = 640.0;
    params.intrinsics.cy = 480.0;
    params.intrinsics.skew = 0.0;

    const auto schema = model.schema();
    params.forwardDistortion.name = "test";
    params.forwardDistortion.coefficients.assign(schema.forwardCoefficientNames.size(), 0.0);
    params.backwardUndistortion.name = "test";
    params.backwardUndistortion.coefficients.assign(schema.backwardCoefficientNames.size(), 0.0);
    return params;
}

void runProjectUnprojectConsistency(const calib::core::ICameraModel &model,
                                    const calib::core::ParameterBlock &params) {
    const std::vector<calib::core::Vec3> points{
        {0.0, 0.0, 1.5},
        {0.15, -0.1, 2.0},
        {-0.25, 0.2, 3.0},
    };

    for (const auto &p : points) {
        const auto px = model.project(p, params);
        assert(isFinite(px));

        const auto ray = model.unproject(px, params);
        assert(isFinite(ray));

        const auto pDir = normalize(p);
        const auto rayDir = normalize(ray);
        const double alignment = dot(pDir, rayDir);
        assert(alignment > 0.80);
    }
}

void runEdgeFiniteCheck(const calib::core::ICameraModel &model,
                        const calib::core::ParameterBlock &params) {
    const double w = params.intrinsics.cx * 2.0;
    const double h = params.intrinsics.cy * 2.0;

    const std::vector<calib::core::Vec2> edgePixels{
        {0.1 * w, 0.1 * h}, {0.9 * w, 0.1 * h},  {0.1 * w, 0.9 * h},
        {0.9 * w, 0.9 * h}, {0.5 * w, 0.05 * h}, {0.5 * w, 0.95 * h},
    };

    for (const auto &px : edgePixels) {
        const auto ray = model.unproject(px, params);
        assert(isFinite(ray));
        assert(norm(ray) > 1e-9);

        const auto reproj = model.project({ray.x * 2.0, ray.y * 2.0, ray.z * 2.0}, params);
        assert(isFinite(reproj));
    }
}

void runSolverSyntheticSmoke(const std::shared_ptr<calib::core::ICameraModel> &model,
                             const calib::core::ParameterBlock &baselineParams) {
    calib::solvers::CeresSolver solver{};

    calib::core::CalibrationProblem problem{};
    problem.initialParameters = baselineParams;
    problem.initialParameters.intrinsics.fx *= 1.05;
    problem.initialParameters.intrinsics.fy *= 0.95;
    problem.initialParameters.intrinsics.cx += 4.0;
    problem.initialParameters.intrinsics.cy -= 3.0;

    for (int frameIdx = 0; frameIdx < 2; ++frameIdx) {
        calib::core::FrameObservations frame{};
        frame.frameId = "synthetic_" + std::to_string(frameIdx);
        frame.imageWidth = 1280;
        frame.imageHeight = 960;

        const double tx = frameIdx == 0 ? 0.0 : 0.05;
        const double ty = frameIdx == 0 ? 0.0 : -0.04;
        const double tz = frameIdx == 0 ? 3.2 : 3.8;

        int pointId = 0;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) {
                const double x = (static_cast<double>(c) - 1.5) * 0.08;
                const double y = (static_cast<double>(r) - 1.0) * 0.08;
                const calib::core::Vec3 objectPt{x, y, 0.0};
                const calib::core::Vec3 pointInCamera{x + tx, y + ty, tz};
                const auto pixel = model->project(pointInCamera, baselineParams);

                calib::core::KeypointObservation kp{};
                kp.pointId = pointId++;
                kp.pixel = pixel;
                kp.pointInTarget = objectPt;
                frame.keypoints.push_back(kp);
            }
        }

        problem.observations.frames.push_back(std::move(frame));
    }

    calib::core::ProjectionModelAdapter adapter{};
    adapter.modelId = model->id();
    adapter.project = [model](const calib::core::Vec3 &pointInCamera,
                              const calib::core::ParameterBlock &params) {
        return model->project(pointInCamera, params);
    };

    calib::core::SolverOptions opts{};
    opts.maxIterations = 40;
    opts.enableOutlierRejection = false;
    const auto result = solver.solve(problem, adapter, opts);

    assert(result.solverSummary.find("Insufficient observations") == std::string::npos);
    assert(!result.frameDiagnostics.empty());
    assert(std::isfinite(result.parameters.intrinsics.fx));
    assert(std::isfinite(result.parameters.intrinsics.fy));
    assert(std::isfinite(result.parameters.intrinsics.cx));
    assert(std::isfinite(result.parameters.intrinsics.cy));
}

} // namespace

int main() {
    using namespace calib::core;

    const auto modelIds = availableCameraModelIds();
    assert(!modelIds.empty());

    for (const auto &modelId : modelIds) {
        const auto model = createCameraModel(modelId);
        assert(model);

        const auto params = makeBaselineParams(*model);
        runProjectUnprojectConsistency(*model, params);
        runEdgeFiniteCheck(*model, params);
        runSolverSyntheticSmoke(model, params);
    }

    return 0;
}
