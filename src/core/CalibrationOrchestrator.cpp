/**
 * @file CalibrationOrchestrator.cpp
 * @brief Implements the detect → evaluate → solve pipeline.
 */
#include "calib/core/CalibrationOrchestrator.hpp"
#include "calib/core/DetectionPipeline.hpp"
#include "calib/core/Logging.hpp"

#include <sstream>
#include <stdexcept>

namespace calib::core {

CalibrationOrchestrator::CalibrationOrchestrator(std::shared_ptr<ITargetDetector> detector,
                                                 std::shared_ptr<ICameraModel> cameraModel,
                                                 std::shared_ptr<ISolverBackend> solverBackend)
    : detector_(std::move(detector)), cameraModel_(std::move(cameraModel)),
      solverBackend_(std::move(solverBackend)) {
    if (!detector_ || !cameraModel_ || !solverBackend_) {
        throw std::invalid_argument("CalibrationOrchestrator requires non-null modules");
    }
}

CalibrationResult
CalibrationOrchestrator::run(const std::vector<std::pair<std::string, cv::Mat>> &frames,
                             const ParameterBlock &initialParameters,
                             const SolverOptions &solverOptions) const {
    // 1) Per-frame detection  2) Target quality gate  3) Nonlinear solve via injected backend
    log(LogLevel::Debug, std::string("orchestrator: stage=detect_start frames=") +
                             std::to_string(frames.size()) + " detector=" + detector_->id());
    ObservationSet observations{};
    observations.targetType = detector_->id();
    observations.frames.reserve(frames.size());

    for (const auto &[frameId, image] : frames) {
        observations.frames.push_back(detector_->detect(image, frameId));
    }
    log(LogLevel::Debug, "orchestrator: stage=detect_end");

    const auto quality = detector_->evaluate(observations);
    log(LogLevel::Debug, std::string("orchestrator: stage=quality_gate valid=") +
                             (quality.valid ? "true" : "false") + " score=" +
                             std::to_string(quality.score) + " reason=" + quality.reason);
    if (!quality.valid) {
        CalibrationResult failed{};
        failed.converged = false;
        failed.solverSummary = "Detection quality failed: " + quality.reason;
        failed.parameters = initialParameters;
        return failed;
    }

    warnIfBelowRecommendedFrameCount(*detector_, observations);

    CalibrationProblem problem{};
    problem.observations = std::move(observations);
    problem.initialParameters = initialParameters;

    ProjectionModelAdapter projectionModel{};
    projectionModel.modelId = cameraModel_->id();
    projectionModel.project = [cameraModel = cameraModel_](const Vec3 &pointInCamera,
                                                           const ParameterBlock &parameters) {
        return cameraModel->project(pointInCamera, parameters);
    };

    log(LogLevel::Debug, std::string("orchestrator: stage=solve_start solver=") +
                             solverBackend_->id() + " model=" + projectionModel.modelId);
    return solverBackend_->solve(problem, projectionModel, solverOptions);
}

CalibrationResult CalibrationOrchestrator::runWithPipelineSettings(
    const std::vector<std::pair<std::string, cv::Mat>> &frames,
    const ParameterBlock &initialParameters, const SolverOptions &solverOptions,
    const PipelineSettings &pipeline) const {
    log(LogLevel::Debug, std::string("orchestrator: stage=detect_start frames=") +
                             std::to_string(frames.size()) + " detector=" + detector_->id() +
                             " pipeline=parallel");
    std::vector<std::optional<FrameObservations>> partial{};
    (void)runParallelTargetDetection(detector_, frames, pipeline, partial);

    ObservationSet observations{};
    observations.targetType = detector_->id();
    observations.frames.reserve(frames.size());
    for (std::size_t i = 0; i < frames.size(); ++i) {
        if (!partial[i].has_value()) {
            log(LogLevel::Warn,
                "orchestrator: skipping frame (detection timed out): " + frames[i].first);
            continue;
        }
        FrameObservations obs = std::move(*partial[i]);
        if (obs.keypoints.empty()) {
            log(LogLevel::Warn,
                "orchestrator: skipping frame (no target points): " + frames[i].first);
            continue;
        }
        observations.frames.push_back(std::move(obs));
    }
    if (observations.frames.empty()) {
        CalibrationResult failed{};
        failed.converged = false;
        failed.solverSummary =
            "All frames failed: every detection timed out or produced no target points.";
        failed.parameters = initialParameters;
        return failed;
    }
    log(LogLevel::Debug,
        "orchestrator: stage=detect_end used_frames=" + std::to_string(observations.frames.size()) +
            " of " + std::to_string(frames.size()));

    DetectionQuality quality = detector_->evaluate(observations);
    if (quality.valid && pipeline.minConvexHullImageAreaRatio > 0.0) {
        if (auto hullErr = evaluateDetectionHullImageCoverage(
                observations, pipeline.minConvexHullImageAreaRatio)) {
            quality.valid = false;
            quality.reason = std::move(*hullErr);
        }
    }
    log(LogLevel::Debug, std::string("orchestrator: stage=quality_gate valid=") +
                             (quality.valid ? "true" : "false") + " score=" +
                             std::to_string(quality.score) + " reason=" + quality.reason);
    if (!quality.valid) {
        CalibrationResult failed{};
        failed.converged = false;
        failed.solverSummary = "Detection quality failed: " + quality.reason;
        failed.parameters = initialParameters;
        return failed;
    }

    warnIfBelowRecommendedFrameCount(*detector_, observations);

    CalibrationProblem problem{};
    problem.observations = std::move(observations);
    problem.initialParameters = initialParameters;

    ProjectionModelAdapter projectionModel{};
    projectionModel.modelId = cameraModel_->id();
    projectionModel.project = [cameraModel = cameraModel_](const Vec3 &pointInCamera,
                                                           const ParameterBlock &parameters) {
        return cameraModel->project(pointInCamera, parameters);
    };

    log(LogLevel::Debug, std::string("orchestrator: stage=solve_start solver=") +
                             solverBackend_->id() + " model=" + projectionModel.modelId);
    return solverBackend_->solve(problem, projectionModel, solverOptions);
}

} // namespace calib::core
