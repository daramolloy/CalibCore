/**
 * @file FrameQualityFilter.cpp
 * @brief Frame-quality metrics and optional CLAHE preprocessing for target detection.
 */
#include "calib/core/FrameQualityFilter.hpp"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace calib::core {

cv::Mat toGray8(const cv::Mat &image) {
    cv::Mat gray{};
    if (image.empty()) {
        return gray;
    }
    if (image.channels() == 1) {
        image.copyTo(gray);
        return gray;
    }
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    return gray;
}

double laplacianVariance(const cv::Mat &gray8) {
    if (gray8.empty() || gray8.type() != CV_8UC1) {
        return 0.0;
    }
    cv::Mat lap{};
    cv::Laplacian(gray8, lap, CV_64F);
    const cv::Scalar m = cv::mean(lap.mul(lap));
    return static_cast<double>(m[0]);
}

FrameQualityEvalResult evaluateFrameQuality(const cv::Mat &gray8,
                                            const FrameQualitySettings &settings) {
    FrameQualityEvalResult out{};
    if (gray8.empty() || gray8.type() != CV_8UC1) {
        out.pass = false;
        out.reason = "empty_or_not_gray8";
        return out;
    }
    out.metrics.laplacianVariance = laplacianVariance(gray8);
    out.metrics.meanLuma = static_cast<double>(cv::mean(gray8)[0]);

    if (settings.minLaplacianVariance > 0.0 &&
        out.metrics.laplacianVariance < settings.minLaplacianVariance) {
        out.pass = false;
        out.reason = "blur_low_laplacian_variance";
        return out;
    }
    if (settings.minMeanLuma >= 0.0 && out.metrics.meanLuma < settings.minMeanLuma) {
        out.pass = false;
        out.reason = "underexposed_mean_luma";
        return out;
    }
    if (settings.maxMeanLuma >= 0.0 && settings.maxMeanLuma <= 255.0 &&
        out.metrics.meanLuma > settings.maxMeanLuma) {
        out.pass = false;
        out.reason = "overexposed_mean_luma";
        return out;
    }
    out.pass = true;
    out.reason = "ok";
    return out;
}

void applyClaheForDetection(const cv::Mat &gray8, cv::Mat &dst,
                            const FrameQualitySettings &settings) {
    if (gray8.empty() || gray8.type() != CV_8UC1) {
        dst.release();
        return;
    }
    const int tile = std::max(2, settings.claheTileSize);
    const double clip = std::max(0.01, settings.claheClipLimit);
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(clip, cv::Size(tile, tile));
    clahe->apply(gray8, dst);
}

bool frameQualityPipelineActive(const FrameQualitySettings &settings) {
    const bool exposureMin = settings.minMeanLuma >= 0.0;
    const bool exposureMax = settings.maxMeanLuma >= 0.0 && settings.maxMeanLuma <= 255.0;
    return settings.claheEnabled || settings.minLaplacianVariance > 0.0 || exposureMin ||
           exposureMax;
}

} // namespace calib::core
