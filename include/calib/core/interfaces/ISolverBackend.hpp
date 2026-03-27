/**
 * @file ISolverBackend.hpp
 * @brief Nonlinear calibration solver interface (bundle adjustment style).
 */
#pragma once

#include <functional>

#include "calib/core/Types.hpp"

namespace calib::core {

/** Observations plus starting intrinsics/distortion for the optimizer. */
struct CalibrationProblem {
    ObservationSet observations{};
    ParameterBlock initialParameters{};
};

/**
 * Type-erased projection used by the solver (typically wraps @ref ICameraModel::project).
 */
struct ProjectionModelAdapter {
    std::string modelId{};
    std::function<Vec2(const Vec3 &, const ParameterBlock &)> project{};
};

class ISolverBackend {
  public:
    virtual ~ISolverBackend() = default;
    virtual const char *id() const = 0;

    virtual CalibrationResult solve(const CalibrationProblem &problem,
                                    const ProjectionModelAdapter &projectionModel,
                                    const SolverOptions &options) const = 0;
};

} // namespace calib::core
