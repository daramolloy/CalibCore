/**
 * @file DoETargetDetector.hpp
 * @brief Diffractive optical element (DoE) spot pattern: centre-first anchor, unbounded lattice
 * BFS.
 *
 * Blob count and diffraction-order extent are **not** fixed: the anchor (bright centre /
 * zero-order) is found first, then neighbors are labeled iteratively along inferred @c du,@c dv
 * steps. Each integer lattice offset @c (r,c) maps to @c pointInTarget via the **2D grating
 * equation** (normal incidence, periods @c d_x, @c d_y in µm): @c u_x = mλ/d_x, @c u_y = nλ/d_y
 * with
 * @c u_x^2+u_y^2 < 1, @c u_z = sqrt(1-u_x^2-u_y^2), then @c pointInTarget = (u_x/u_z, u_y/u_z, 1).
 * Angular spacing between consecutive orders is **not** constant (unlike a dot grid pitch).
 *
 * The registered target id remains @c "doe" (executable / factory) for backward compatibility.
 */
#pragma once

#include "calib/core/interfaces/ITargetDetector.hpp"

namespace calib::targets {

class DoETargetDetector final : public core::ITargetDetector {
  public:
    /** @param wavelengthUm Illumination wavelength (µm); @param periodXUm @param periodYUm grating
     * period d_x, d_y (µm). */
    DoETargetDetector(float wavelengthUm = 0.6328F, float periodXUm = 43.9F,
                      float periodYUm = 43.9F);

    const char *id() const override;
    core::CaptureRequirements captureRequirements() const override;
    core::FrameObservations detect(const cv::Mat &image, const std::string &frameId) const override;
    core::DetectionQuality evaluate(const core::ObservationSet &observations) const override;
    std::shared_ptr<core::ITargetDetector> cloneForParallelDetection() const override;

  private:
    float wavelengthUm_;
    float periodXUm_;
    float periodYUm_;
};

} // namespace calib::targets
