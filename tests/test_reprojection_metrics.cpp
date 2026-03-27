/**
 * @file test_reprojection_metrics.cpp
 * @brief Unit tests for @ref calib::core::ReprojectionMetrics and FOV helpers.
 */
#include <cassert>
#include <cmath>

#include "calib/core/ReprojectionMetrics.hpp"
#include "calib/core/Types.hpp"
#include "calib/core/interfaces/ISolverBackend.hpp"
#include "calib/models/PinholeModel.hpp"

namespace {

calib::core::KeypointObservation makeKp(double tx, double ty, double tz, double px, double py) {
    calib::core::KeypointObservation k{};
    k.pointInTarget = {tx, ty, tz};
    k.pixel = {px, py};
    return k;
}

calib::core::FrameObservations makePlanarFrame(const std::string &id, int w, int h) {
    calib::core::FrameObservations f{};
    f.frameId = id;
    f.imageWidth = w;
    f.imageHeight = h;
    // Square in z=0 plane; pixels match pinhole K with identity pose + t=(0,0,1) (see below).
    const double fx = 500.0;
    const double fy = 500.0;
    const double cx = 320.0;
    const double cy = 240.0;
    const double pts[4][3] = {{0.0, 0.0, 0.0}, {0.1, 0.0, 0.0}, {0.1, 0.1, 0.0}, {0.0, 0.1, 0.0}};
    for (int i = 0; i < 4; ++i) {
        const double x = pts[i][0];
        const double y = pts[i][1];
        const double zc = 1.0;
        const double u = fx * (x / zc) + cx;
        const double v = fy * (y / zc) + cy;
        f.keypoints.push_back(makeKp(x, y, 0.0, u, v));
    }
    return f;
}

calib::core::ParameterBlock makePinholeParams() {
    calib::core::ParameterBlock pb{};
    pb.cameraModelId = "pinhole";
    pb.intrinsics = {500.0, 500.0, 320.0, 240.0, 0.0};
    return pb;
}

void test_fov_applicability() {
    assert(calib::core::isRectilinearFovReportingApplicable("pinhole"));
    assert(calib::core::isRectilinearFovReportingApplicable("pinhole_radtan_dual"));
    assert(!calib::core::isRectilinearFovReportingApplicable("kannala_brandt_fisheye"));
    assert(!calib::core::isRectilinearFovReportingApplicable("omni"));
}

void test_pinhole_fov_degrees() {
    std::string skewNote{};
    const auto fov = calib::core::computePinholeRectilinearFovDegrees(500.0, 500.0, 320.0, 240.0,
                                                                      0.0, 640, 480, &skewNote);
    assert(fov.applicable);
    assert(fov.horizontal > 40.0 && fov.horizontal < 100.0);
    assert(fov.vertical > 30.0 && fov.vertical < 90.0);
    assert(fov.diagonal > fov.horizontal * 0.9);
    assert(skewNote.empty());
}

void test_reprojection_distribution_zero_residual() {
    calib::models::PinholeModel model{};
    calib::core::ProjectionModelAdapter pm{};
    pm.modelId = model.id();
    pm.project = [&model](const calib::core::Vec3 &p, const calib::core::ParameterBlock &pb) {
        return model.project(p, pb);
    };

    calib::core::ObservationSet obs{};
    obs.targetType = "checkerboard";
    obs.frames.push_back(makePlanarFrame("f0", 640, 480));
    obs.frames.push_back(makePlanarFrame("f1", 640, 480));

    calib::core::CalibrationResult result{};
    result.parameters = makePinholeParams();
    result.converged = true;
    result.frameDiagnostics.resize(2);
    for (int i = 0; i < 2; ++i) {
        result.frameDiagnostics[static_cast<std::size_t>(i)].frameId =
            obs.frames[static_cast<std::size_t>(i)].frameId;
        result.frameDiagnostics[static_cast<std::size_t>(i)].pointCount = 4;
        result.frameDiagnostics[static_cast<std::size_t>(i)].angleAxis = {0.0, 0.0, 0.0};
        result.frameDiagnostics[static_cast<std::size_t>(i)].translation = {0.0, 0.0, 1.0};
    }

    const auto dist =
        calib::core::computeReprojectionErrorDistribution(obs, result, pm, obs.targetType);
    assert(dist.valid);
    assert(dist.totalPoints == 8U);
    assert(dist.frameCount == 2U);
    assert(dist.rmsPx < 1e-9);
    assert(dist.meanAbsPx < 1e-9);
    assert(dist.medianAbsPx < 1e-9);
    assert(dist.maxAbsPx < 1e-9);
    assert(dist.perFrameMeanAbsPx.size() == 2U);
}

void test_reprojection_mismatch_frames_returns_invalid() {
    calib::models::PinholeModel model{};
    calib::core::ProjectionModelAdapter pm{};
    pm.modelId = model.id();
    pm.project = [&model](const calib::core::Vec3 &p, const calib::core::ParameterBlock &pb) {
        return model.project(p, pb);
    };

    calib::core::ObservationSet obs{};
    obs.targetType = "checkerboard";
    obs.frames.push_back(makePlanarFrame("f0", 640, 480));

    calib::core::CalibrationResult result{};
    result.parameters = makePinholeParams();
    result.frameDiagnostics.resize(2);

    const auto dist =
        calib::core::computeReprojectionErrorDistribution(obs, result, pm, obs.targetType);
    assert(!dist.valid);
}

void test_reprojection_empty_diagnostics() {
    calib::models::PinholeModel model{};
    calib::core::ProjectionModelAdapter pm{};
    pm.modelId = model.id();
    pm.project = [&model](const calib::core::Vec3 &p, const calib::core::ParameterBlock &pb) {
        return model.project(p, pb);
    };
    calib::core::ObservationSet obs{};
    obs.targetType = "checkerboard";
    obs.frames.push_back(makePlanarFrame("f0", 640, 480));
    obs.frames.push_back(makePlanarFrame("f1", 640, 480));
    calib::core::CalibrationResult result{};
    result.parameters = makePinholeParams();
    const auto dist =
        calib::core::computeReprojectionErrorDistribution(obs, result, pm, obs.targetType);
    assert(!dist.valid);
}

void test_reprojection_no_projection_callback() {
    calib::core::ProjectionModelAdapter pm{};
    calib::core::ObservationSet obs{};
    obs.frames.push_back(makePlanarFrame("f0", 640, 480));
    obs.frames.push_back(makePlanarFrame("f1", 640, 480));
    calib::core::CalibrationResult result{};
    result.parameters = makePinholeParams();
    result.frameDiagnostics.resize(2);
    const auto dist =
        calib::core::computeReprojectionErrorDistribution(obs, result, pm, "checkerboard");
    assert(!dist.valid);
}

} // namespace

int main() {
    test_fov_applicability();
    test_pinhole_fov_degrees();
    test_reprojection_distribution_zero_residual();
    test_reprojection_mismatch_frames_returns_invalid();
    test_reprojection_empty_diagnostics();
    test_reprojection_no_projection_callback();
    return 0;
}
