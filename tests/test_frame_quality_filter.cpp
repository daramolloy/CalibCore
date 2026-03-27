/**
 * @file test_frame_quality_filter.cpp
 * @brief Unit tests for @ref calib::core::FrameQualityFilter metrics and thresholds.
 */
#include <cassert>
#include <cmath>

#include <opencv2/imgproc.hpp>

#include "calib/core/FrameQualityFilter.hpp"

int main() {
    using calib::core::evaluateFrameQuality;
    using calib::core::frameQualityPipelineActive;
    using calib::core::FrameQualitySettings;
    using calib::core::laplacianVariance;

    cv::Mat sharp(80, 80, CV_8UC1);
    cv::randu(sharp, 40, 200);

    const double vSharp = laplacianVariance(sharp);
    cv::Mat blur{};
    cv::GaussianBlur(sharp, blur, cv::Size(25, 25), 8.0);
    const double vBlur = laplacianVariance(blur);
    assert(vSharp > vBlur);

    FrameQualitySettings s{};
    s.minLaplacianVariance = (vSharp + vBlur) * 0.5;
    assert(evaluateFrameQuality(sharp, s).pass);
    assert(!evaluateFrameQuality(blur, s).pass);

    s = FrameQualitySettings{};
    s.minMeanLuma = 100.0;
    cv::Mat dark(12, 12, CV_8UC1, cv::Scalar(20));
    assert(!evaluateFrameQuality(dark, s).pass);

    s = FrameQualitySettings{};
    s.maxMeanLuma = 200.0;
    cv::Mat bright(8, 8, CV_8UC1, cv::Scalar(250));
    assert(!evaluateFrameQuality(bright, s).pass);

    assert(!frameQualityPipelineActive(FrameQualitySettings{}));
    FrameQualitySettings active{};
    active.claheEnabled = true;
    assert(frameQualityPipelineActive(active));

    return 0;
}
