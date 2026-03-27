/**
 * @file CeresSolverOptionsWire.hpp
 * @brief Maps @ref calib::core::SolverOptions::ceres into @c ceres::Solver::Options.
 */
#pragma once

#include <ceres/solver.h>

#include "calib/core/Types.hpp"

namespace calib::solvers {

/** Fills @p out from @p opt.ceres (and @p opt.maxIterations → @c max_num_iterations). */
void wireCeresSolverOptions(const calib::core::SolverOptions &opt, ceres::Solver::Options &out);

} // namespace calib::solvers
