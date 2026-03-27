/**
 * @file ICameraModel.hpp
 * @brief Abstract camera projection model: intrinsics + distortion live in @ref ParameterBlock.
 */
#pragma once

#include <string>
#include <vector>

#include "calib/core/Types.hpp"

namespace calib::core {

/** Human-readable names for parameters (for UIs and serialization). */
struct ModelParameterSchema {
    std::string modelId{};
    std::vector<std::string> intrinsicNames{};
    std::vector<std::string> forwardCoefficientNames{};
    std::vector<std::string> backwardCoefficientNames{};
};

/**
 * Pluggable camera geometry: project 3D points in the camera frame to pixels and invert with
 * unproject. Implementations must be consistent with the solver’s use of @ref ParameterBlock.
 */
class ICameraModel {
  public:
    virtual ~ICameraModel() = default;

    virtual const char *id() const = 0;
    virtual ModelParameterSchema schema() const = 0;

    /** Map a point in the camera frame (typically in front of the camera, Z > 0) to image pixels.
     */
    virtual Vec2 project(const Vec3 &pointInCamera, const ParameterBlock &parameters) const = 0;

    /** Map a pixel to a unit direction in the camera frame (ray from the optical center). */
    virtual Vec3 unproject(const Vec2 &pixel, const ParameterBlock &parameters) const = 0;
};

} // namespace calib::core
