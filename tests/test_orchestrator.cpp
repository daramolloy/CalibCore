/**
 * @file test_orchestrator.cpp
 * @brief @ref calib::core::CalibrationOrchestrator with fakes: null-module guard, quality-gate
 * skip, happy path.
 */
#include <cassert>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "calib/core/CalibrationOrchestrator.hpp"
#include "calib/core/CalibrationRunConfig.hpp"

namespace {

/** Minimal detector: one synthetic keypoint per frame; quality toggled by constructor flag. */
class FakeTargetDetector final : public calib::core::ITargetDetector {
  public:
    explicit FakeTargetDetector(bool qualityValid) : qualityValid_(qualityValid) {}

    const char *id() const override {
        return "fake_target";
    }

    calib::core::CaptureRequirements captureRequirements() const override {
        return {.policy = calib::core::CaptureRequirements::Policy::MultiFrame, .minFrames = 1};
    }

    calib::core::FrameObservations detect(const cv::Mat &image,
                                          const std::string &frameId) const override {
        calib::core::FrameObservations out{};
        out.frameId = frameId;
        out.imageWidth = image.cols;
        out.imageHeight = image.rows;
        calib::core::KeypointObservation kp{};
        kp.pointId = 0;
        kp.pixel = {.x = 10.0, .y = 20.0};
        kp.pointInTarget = {.x = 0.0, .y = 0.0, .z = 0.0};
        out.keypoints.push_back(kp);
        return out;
    }

    calib::core::DetectionQuality
    evaluate(const calib::core::ObservationSet &observations) const override {
        if (!qualityValid_) {
            return {.valid = false, .score = 0.2, .reason = "fake quality fail"};
        }
        return {.valid = !observations.frames.empty(), .score = 1.0, .reason = "ok"};
    }

    std::shared_ptr<calib::core::ITargetDetector> cloneForParallelDetection() const override {
        return std::make_shared<FakeTargetDetector>(qualityValid_);
    }

  private:
    bool qualityValid_;
};

class FakeCameraModel final : public calib::core::ICameraModel {
  public:
    const char *id() const override {
        return "fake_model";
    }

    calib::core::ModelParameterSchema schema() const override {
        return {.modelId = id(), .intrinsicNames = {"fx", "fy", "cx", "cy", "skew"}};
    }

    calib::core::Vec2 project(const calib::core::Vec3 &pointInCamera,
                              const calib::core::ParameterBlock &) const override {
        return {.x = pointInCamera.x, .y = pointInCamera.y};
    }

    calib::core::Vec3 unproject(const calib::core::Vec2 &pixel,
                                const calib::core::ParameterBlock &) const override {
        return {.x = pixel.x, .y = pixel.y, .z = 1.0};
    }
};

/** Counts invocations and echoes observation count / model id. */
class FakeSolver final : public calib::core::ISolverBackend {
  public:
    mutable int callCount{0};
    mutable std::string lastModelId{};
    mutable std::size_t lastFrameCount{0};

    const char *id() const override {
        return "fake_solver";
    }

    calib::core::CalibrationResult solve(const calib::core::CalibrationProblem &problem,
                                         const calib::core::ProjectionModelAdapter &projectionModel,
                                         const calib::core::SolverOptions &) const override {
        ++callCount;
        lastModelId = projectionModel.modelId;
        lastFrameCount = problem.observations.frames.size();
        calib::core::CalibrationResult result{};
        result.converged = true;
        result.parameters = problem.initialParameters;
        result.parameters.cameraModelId = projectionModel.modelId;
        result.solverSummary = "ok";
        return result;
    }
};

} // namespace

int main() {
    using namespace calib::core;

    // Constructor rejects null modules.
    bool threw = false;
    try {
        auto detector = std::make_shared<FakeTargetDetector>(true);
        auto model = std::make_shared<FakeCameraModel>();
        (void)CalibrationOrchestrator(detector, model, nullptr);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);

    // Failing quality path returns early and does not call solver.
    auto badDetector = std::make_shared<FakeTargetDetector>(false);
    auto model = std::make_shared<FakeCameraModel>();
    auto solver = std::make_shared<FakeSolver>();
    CalibrationOrchestrator badOrchestrator(badDetector, model, solver);
    ParameterBlock initial{};
    initial.cameraModelId = "initial";
    std::vector<std::pair<std::string, cv::Mat>> frames{};
    frames.emplace_back("f0", cv::Mat::zeros(20, 20, CV_8UC1));
    const auto failed = badOrchestrator.run(frames, initial, SolverOptions{});
    assert(!failed.converged);
    assert(failed.parameters.cameraModelId == "initial");
    assert(failed.solverSummary.find("Detection quality failed") != std::string::npos);
    assert(solver->callCount == 0);

    // Success path calls solver with projection adapter/model id.
    auto okDetector = std::make_shared<FakeTargetDetector>(true);
    auto okSolver = std::make_shared<FakeSolver>();
    CalibrationOrchestrator orchestrator(okDetector, model, okSolver);
    const auto success = orchestrator.run(frames, initial, SolverOptions{});
    assert(success.converged);
    assert(success.parameters.cameraModelId == "fake_model");
    assert(okSolver->callCount == 1);
    assert(okSolver->lastModelId == "fake_model");
    assert(okSolver->lastFrameCount == 1);

    // Pipeline path matches simple detect when pipeline uses defaults (full-res, no gates).
    const auto pipeCfg = calib::core::makeDefaultCalibrationRunConfig();
    const auto pipelined =
        orchestrator.runWithPipelineSettings(frames, initial, SolverOptions{}, pipeCfg.pipeline);
    assert(pipelined.converged);
    assert(pipelined.parameters.cameraModelId == "fake_model");
    assert(okSolver->callCount == 2);
    assert(okSolver->lastFrameCount == 1);

    return 0;
}
