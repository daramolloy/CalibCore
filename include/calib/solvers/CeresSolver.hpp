/**
 * @file CeresSolver.hpp
 * @brief Ceres-based bundle adjustment with numeric derivatives and optional Huber loss / outlier
 * pass.
 */
#pragma once

#include "calib/core/interfaces/ISolverBackend.hpp"

namespace calib::solvers {

class CeresSolver final : public core::ISolverBackend {
  public:
    const char *id() const override;
    core::CalibrationResult solve(const core::CalibrationProblem &problem,
                                  const core::ProjectionModelAdapter &projectionModel,
                                  const core::SolverOptions &options) const override;
};

} // namespace calib::solvers
