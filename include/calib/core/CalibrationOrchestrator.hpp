/**
 * @file CalibrationOrchestrator.hpp
 * @brief High-level pipeline: detect targets on all frames → quality gate → solve.
 */
#pragma once

#include <memory>
#include <utility>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "calib/core/CalibrationRunConfig.hpp"
#include "calib/core/Types.hpp"
#include "calib/core/interfaces/ICameraModel.hpp"
#include "calib/core/interfaces/ISolverBackend.hpp"
#include "calib/core/interfaces/ITargetDetector.hpp"

namespace calib::core {

/**
 * Library-friendly calibration entrypoint (used by tests and tools; `CalibCore` has its own
 * orchestration).
 */
class CalibrationOrchestrator {
  public:
    CalibrationOrchestrator(std::shared_ptr<ITargetDetector> detector,
                            std::shared_ptr<ICameraModel> cameraModel,
                            std::shared_ptr<ISolverBackend> solverBackend);

    CalibrationResult run(const std::vector<std::pair<std::string, cv::Mat>> &frames,
                          const ParameterBlock &initialParameters,
                          const SolverOptions &solverOptions) const;

    /**
     * Same as @ref run() but uses @ref runParallelTargetDetection (resize, frame-quality gates,
     * CLAHE, timeout, optional parallelism) so behavior matches the main application.
     */
    CalibrationResult
    runWithPipelineSettings(const std::vector<std::pair<std::string, cv::Mat>> &frames,
                            const ParameterBlock &initialParameters,
                            const SolverOptions &solverOptions,
                            const PipelineSettings &pipeline) const;

  private:
    std::shared_ptr<ITargetDetector> detector_;
    std::shared_ptr<ICameraModel> cameraModel_;
    std::shared_ptr<ISolverBackend> solverBackend_;
};

} // namespace calib::core
