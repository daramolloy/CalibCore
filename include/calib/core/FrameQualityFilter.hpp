/**
 * @file FrameQualityFilter.hpp
 * @brief Image-level gates (Laplacian blur score, mean luma) and optional CLAHE for detection.
 */
#pragma once

#include <string>

#include <opencv2/core.hpp>

#include "calib/core/CalibrationRunConfig.hpp"

namespace calib::core {

/** Metrics computed on 8-bit grayscale (same domain as detection after optional downscale). */
struct FrameQualityMetrics {
    double laplacianVariance{0.0};
    double meanLuma{0.0};
};

struct FrameQualityEvalResult {
    bool pass{true};
    std::string reason{"ok"};
    FrameQualityMetrics metrics{};
};

/** Convert BGR or single-channel 8-bit image to grayscale (copy if already gray). */
cv::Mat toGray8(const cv::Mat &image);

/**
 * Laplacian focus measure: mean of squared Laplacian response (higher = sharper).
 * @param gray8 8-bit single channel.
 */
double laplacianVariance(const cv::Mat &gray8);

/**
 * Apply thresholds from @c FrameQualitySettings (0 / negative sentinels = disabled).
 * @param gray8 8-bit grayscale.
 */
FrameQualityEvalResult evaluateFrameQuality(const cv::Mat &gray8,
                                            const FrameQualitySettings &settings);

/** CLAHE on @p gray8 into @p dst (8-bit). Clamps tile size to at least 2. */
void applyClaheForDetection(const cv::Mat &gray8, cv::Mat &dst,
                            const FrameQualitySettings &settings);

/** True if any frame-quality option requires converting to gray and/or CLAHE. */
bool frameQualityPipelineActive(const FrameQualitySettings &settings);

} // namespace calib::core
