/**
 * @file AsymmetricCircleGridTargetDetector.cpp
 * @brief Asymmetric circle grid: @c findCirclesGrid with @c CALIB_CB_ASYMMETRIC_GRID.
 */
#include "calib/targets/AsymmetricCircleGridTargetDetector.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace calib::targets {

namespace {

double roughPosePlanarRmsPx(const std::vector<cv::Point3f> &objectXyz,
                            const std::vector<cv::Point2f> &imageUv, int imageWidth,
                            int imageHeight) {
    if (objectXyz.size() < 4U || objectXyz.size() != imageUv.size() || imageWidth <= 0 ||
        imageHeight <= 0) {
        return 1.0e12;
    }
    double uMin = static_cast<double>(imageUv[0].x);
    double uMax = static_cast<double>(imageUv[0].x);
    double vMin = static_cast<double>(imageUv[0].y);
    double vMax = static_cast<double>(imageUv[0].y);
    for (const auto &pt : imageUv) {
        uMin = std::min(uMin, static_cast<double>(pt.x));
        uMax = std::max(uMax, static_cast<double>(pt.x));
        vMin = std::min(vMin, static_cast<double>(pt.y));
        vMax = std::max(vMax, static_cast<double>(pt.y));
    }
    double minOx = static_cast<double>(objectXyz[0].x);
    double maxOx = minOx;
    double minOy = static_cast<double>(objectXyz[0].y);
    double maxOy = minOy;
    for (const auto &o : objectXyz) {
        const double ox = static_cast<double>(o.x);
        const double oy = static_cast<double>(o.y);
        minOx = std::min(minOx, ox);
        maxOx = std::max(maxOx, ox);
        minOy = std::min(minOy, oy);
        maxOy = std::max(maxOy, oy);
    }
    const double objSx = std::max(1e-9, maxOx - minOx);
    const double objSy = std::max(1e-9, maxOy - minOy);
    const double spanU = std::max(1.0, uMax - uMin);
    const double spanV = std::max(1.0, vMax - vMin);
    const double fxEst = 0.5 * (spanU / std::max(1e-9, objSx) + spanV / std::max(1e-9, objSy));
    const double fx =
        std::clamp(fxEst, 200.0, static_cast<double>(std::max(imageWidth, imageHeight)) * 6.0);
    const double fy = fx;
    const double cx = 0.5 * (uMin + uMax);
    const double cy = 0.5 * (vMin + vMax);
    const cv::Mat K = (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
    const cv::Mat dist = cv::Mat::zeros(4, 1, CV_64F);
    cv::Mat rvec{};
    cv::Mat tvec{};
    if (!cv::solvePnP(objectXyz, imageUv, K, dist, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE)) {
        return 1.0e12;
    }
    std::vector<cv::Point2f> projected{};
    cv::projectPoints(objectXyz, rvec, tvec, K, dist, projected);
    if (projected.size() != objectXyz.size()) {
        return 1.0e12;
    }
    double sumSq = 0.0;
    for (std::size_t i = 0; i < projected.size(); ++i) {
        const double du = static_cast<double>(projected[i].x - imageUv[i].x);
        const double dv = static_cast<double>(projected[i].y - imageUv[i].y);
        sumSq += du * du + dv * dv;
    }
    return std::sqrt(sumSq / static_cast<double>(projected.size()));
}

bool findAsymmetricCirclesGridMultiPass(const cv::Mat &gray, const cv::Size &patternSize,
                                        std::vector<cv::Point2f> &centers, bool skipClaheFallback) {
    const cv::TermCriteria criteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.001);
    const int flagsCluster = cv::CALIB_CB_ASYMMETRIC_GRID | cv::CALIB_CB_CLUSTERING;
    if (cv::findCirclesGrid(gray, patternSize, centers, flagsCluster) &&
        static_cast<int>(centers.size()) == patternSize.height * patternSize.width) {
        cv::cornerSubPix(gray, centers, cv::Size(5, 5), cv::Size(-1, -1), criteria);
        return true;
    }
    centers.clear();
    if (cv::findCirclesGrid(gray, patternSize, centers, cv::CALIB_CB_ASYMMETRIC_GRID) &&
        static_cast<int>(centers.size()) == patternSize.height * patternSize.width) {
        cv::cornerSubPix(gray, centers, cv::Size(5, 5), cv::Size(-1, -1), criteria);
        return true;
    }
    centers.clear();
    if (!skipClaheFallback) {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
        cv::Mat enhanced{};
        clahe->apply(gray, enhanced);
        if (cv::findCirclesGrid(enhanced, patternSize, centers, flagsCluster) &&
            static_cast<int>(centers.size()) == patternSize.height * patternSize.width) {
            cv::cornerSubPix(gray, centers, cv::Size(5, 5), cv::Size(-1, -1), criteria);
            return true;
        }
        centers.clear();
        if (cv::findCirclesGrid(enhanced, patternSize, centers, cv::CALIB_CB_ASYMMETRIC_GRID) &&
            static_cast<int>(centers.size()) == patternSize.height * patternSize.width) {
            cv::cornerSubPix(gray, centers, cv::Size(5, 5), cv::Size(-1, -1), criteria);
            return true;
        }
        centers.clear();
    }
    return false;
}

} // namespace

AsymmetricCircleGridTargetDetector::AsymmetricCircleGridTargetDetector(
    int rows, int cols, float spacingMeters, bool skipInternalClaheFallback)
    : rows_(rows), cols_(cols), spacingMeters_(spacingMeters),
      skipInternalClaheFallback_(skipInternalClaheFallback) {}

const char *AsymmetricCircleGridTargetDetector::id() const {
    return "asymmetric_circles";
}

core::CaptureRequirements AsymmetricCircleGridTargetDetector::captureRequirements() const {
    return {.policy = core::CaptureRequirements::Policy::MultiFrame, .minFrames = 10};
}

core::FrameObservations
AsymmetricCircleGridTargetDetector::detect(const cv::Mat &image, const std::string &frameId) const {
    core::FrameObservations out{};
    out.frameId = frameId;
    out.imageWidth = image.cols;
    out.imageHeight = image.rows;

    if (image.empty() || rows_ <= 0 || cols_ <= 0) {
        return out;
    }

    cv::Mat gray{};
    if (image.channels() == 1) {
        gray = image;
    } else {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    std::vector<cv::Point2f> centers{};
    const cv::Size patternSize(cols_, rows_);
    if (!findAsymmetricCirclesGridMultiPass(gray, patternSize, centers,
                                            skipInternalClaheFallback_)) {
        return out;
    }

    // OpenCV asymmetric circles object layout (matches samples/cpp/calibration.cpp).
    std::vector<cv::Point3f> objA{};
    std::vector<cv::Point3f> objB{};
    objA.reserve(centers.size());
    objB.reserve(centers.size());
    const double p = static_cast<double>(spacingMeters_);
    const int cols = cols_;
    const int rows = rows_;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const float xA = static_cast<float>((2 * j + (i % 2)) * p);
            const float yA = static_cast<float>(i * p);
            objA.emplace_back(xA, yA, 0.F);
            const int jj = cols - 1 - j;
            const int ii = rows - 1 - i;
            const float xB = static_cast<float>((2 * jj + (ii % 2)) * p);
            const float yB = static_cast<float>(ii * p);
            objB.emplace_back(xB, yB, 0.F);
        }
    }
    const double rmsA = roughPosePlanarRmsPx(objA, centers, out.imageWidth, out.imageHeight);
    const double rmsB = roughPosePlanarRmsPx(objB, centers, out.imageWidth, out.imageHeight);
    const bool useFlip180 = rmsB < rmsA;

    out.keypoints.reserve(centers.size());
    for (std::size_t idx = 0; idx < centers.size(); ++idx) {
        const int i = static_cast<int>(idx) / cols_;
        const int j = static_cast<int>(idx) % cols_;
        const int ii = useFlip180 ? (rows_ - 1 - i) : i;
        const int jj = useFlip180 ? (cols_ - 1 - j) : j;
        const double x =
            static_cast<double>((2 * jj + (ii % 2))) * static_cast<double>(spacingMeters_);
        const double y = static_cast<double>(ii) * static_cast<double>(spacingMeters_);
        core::KeypointObservation keypoint{};
        keypoint.pointId = static_cast<int>(idx);
        keypoint.pixel.x = centers[idx].x;
        keypoint.pixel.y = centers[idx].y;
        keypoint.pointInTarget.x = x;
        keypoint.pointInTarget.y = y;
        keypoint.pointInTarget.z = 0.0;
        keypoint.confidence = 1.0;
        out.keypoints.push_back(keypoint);
    }
    return out;
}

core::DetectionQuality
AsymmetricCircleGridTargetDetector::evaluate(const core::ObservationSet &observations) const {
    if (observations.frames.empty()) {
        return {.valid = false, .score = 0.0, .reason = "No frames provided"};
    }

    const auto minFrames = captureRequirements().minFrames;
    std::size_t validFrames = 0;
    const auto expectedPoints = static_cast<std::size_t>(std::max(0, rows_) * std::max(0, cols_));
    double coverage = 0.0;
    for (const auto &frame : observations.frames) {
        if (!frame.keypoints.empty()) {
            ++validFrames;
        }
        if (expectedPoints > 0U) {
            coverage +=
                static_cast<double>(frame.keypoints.size()) / static_cast<double>(expectedPoints);
        }
    }
    coverage /= static_cast<double>(observations.frames.size());

    if (validFrames == 0U) {
        return {
            .valid = false, .score = 0.0, .reason = "No valid asymmetric circle grid detections"};
    }

    const double frameFactor =
        std::min(1.0, static_cast<double>(validFrames) / static_cast<double>(minFrames));
    const double score = coverage * frameFactor;

    return {.valid = true, .score = score, .reason = "ok"};
}

std::shared_ptr<core::ITargetDetector>
AsymmetricCircleGridTargetDetector::cloneForParallelDetection() const {
    return std::make_shared<AsymmetricCircleGridTargetDetector>(rows_, cols_, spacingMeters_,
                                                                skipInternalClaheFallback_);
}

} // namespace calib::targets
