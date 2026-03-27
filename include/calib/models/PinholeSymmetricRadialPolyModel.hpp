/**
 * @file PinholeSymmetricRadialPolyModel.hpp
 * @brief Symmetric radial polynomial only (no tangential terms).
 */
#pragma once

#include "calib/core/interfaces/ICameraModel.hpp"

namespace calib::models {

class PinholeSymmetricRadialPolyModel final : public core::ICameraModel {
  public:
    const char *id() const override;
    core::ModelParameterSchema schema() const override;
    core::Vec2 project(const core::Vec3 &pointInCamera,
                       const core::ParameterBlock &parameters) const override;
    core::Vec3 unproject(const core::Vec2 &pixel,
                         const core::ParameterBlock &parameters) const override;
};

} // namespace calib::models
