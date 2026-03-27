/**
 * @file ReprojectionMetrics.hpp
 * @brief Post-solve reprojection error distribution and pinhole FOV helpers.
 */
#pragma once

#include "calib/core/Types.hpp"
#include "calib/core/interfaces/ISolverBackend.hpp"

namespace calib::core {

/**
 * Recomputes per-point Euclidean reprojection errors using the same pose convention as Ceres
 * (angle-axis + translation per frame, object points in target frame).
 * @pre @p result.frameDiagnostics matches the filtered frames Ceres used (same order/count).
 */
ReprojectionErrorDistribution computeReprojectionErrorDistribution(
    const ObservationSet &observations, const CalibrationResult &result,
    const ProjectionModelAdapter &projection, const std::string &targetType);

/**
 * Pinhole-style FOV from intrinsics and image size. Skew is ignored for the angle estimate
 * when @c std::abs(skew) < 1e-6; otherwise @p skewWarning is set in @p outNote if non-null.
 */
RectilinearFovDegrees computePinholeRectilinearFovDegrees(double fx, double fy, double cx,
                                                          double cy, double skew, int imageWidth,
                                                          int imageHeight,
                                                          std::string *skewWarning = nullptr);

/** True when horizontal/vertical FOV from @ref computePinholeRectilinearFovDegrees is meaningful.
 */
bool isRectilinearFovReportingApplicable(const std::string &cameraModelId);

} // namespace calib::core
