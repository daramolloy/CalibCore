/**
 * @file CheckerboardTargetDetector.cpp
 * @brief Chessboard inner corners: @c findChessboardCornersSB then classic fallback + @c
 * cornerSubPix.
 */
#include "calib/targets/CheckerboardTargetDetector.hpp"
#include "calib/core/Logging.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace calib::targets {

namespace {

double angleAtVertexDeg(const cv::Point2f &before, const cv::Point2f &vertex,
                        const cv::Point2f &after) {
    const cv::Point2f v1 = before - vertex;
    const cv::Point2f v2 = after - vertex;
    const double n1 = cv::norm(v1);
    const double n2 = cv::norm(v2);
    if (n1 < 1e-6 || n2 < 1e-6) {
        return 0.0;
    }
    double c = static_cast<double>(v1.dot(v2)) / (n1 * n2);
    c = std::clamp(c, -1.0, 1.0);
    return std::acos(c) * 180.0 / std::numbers::pi;
}

bool validateCheckerboardGeometry(const std::vector<cv::Point2f> &corners, int rows, int cols,
                                  const CheckerboardDetectionPolicy &policy) {
    if (static_cast<int>(corners.size()) != rows * cols) {
        return false;
    }
    const bool checkAngles = policy.maxQuadAngleDeviationDeg > 0.0;
    const bool checkRatio = policy.maxSideLengthRatio > 0.0;
    const bool checkH = policy.maxHomographyRmsPx > 0.0;

    if ((checkAngles || checkRatio) && (rows < 2 || cols < 2)) {
        return false;
    }

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            const cv::Point2f &p00 = corners[static_cast<std::size_t>(r * cols + c)];
            const cv::Point2f &p01 = corners[static_cast<std::size_t>(r * cols + c + 1)];
            const cv::Point2f &p11 = corners[static_cast<std::size_t>((r + 1) * cols + c + 1)];
            const cv::Point2f &p10 = corners[static_cast<std::size_t>((r + 1) * cols + c)];

            if (checkAngles) {
                const double a0 = angleAtVertexDeg(p10, p00, p01);
                const double a1 = angleAtVertexDeg(p00, p01, p11);
                const double a2 = angleAtVertexDeg(p01, p11, p10);
                const double a3 = angleAtVertexDeg(p11, p10, p00);
                const double dev = std::max({std::abs(a0 - 90.0), std::abs(a1 - 90.0),
                                             std::abs(a2 - 90.0), std::abs(a3 - 90.0)});
                if (dev > policy.maxQuadAngleDeviationDeg) {
                    return false;
                }
            }
            if (checkRatio) {
                const double s0 = cv::norm(p01 - p00);
                const double s1 = cv::norm(p11 - p01);
                const double s2 = cv::norm(p10 - p11);
                const double s3 = cv::norm(p00 - p10);
                const double smin = std::min({s0, s1, s2, s3});
                const double smax = std::max({s0, s1, s2, s3});
                if (smin < 1e-6) {
                    return false;
                }
                const double ratio = smax / smin;
                if (ratio > policy.maxSideLengthRatio) {
                    return false;
                }
            }
        }
    }

    if (checkH) {
        std::vector<cv::Point2f> objPts{};
        objPts.reserve(static_cast<std::size_t>(rows * cols));
        for (int i = 0; i < rows * cols; ++i) {
            const int row = i / cols;
            const int col = i % cols;
            objPts.emplace_back(static_cast<float>(col), static_cast<float>(row));
        }
        const cv::Mat h = cv::findHomography(objPts, corners, 0);
        if (h.empty()) {
            return false;
        }
        std::vector<cv::Point2f> projected{};
        cv::perspectiveTransform(objPts, projected, h);
        double sumSq = 0.0;
        for (std::size_t i = 0; i < corners.size(); ++i) {
            const double dx = static_cast<double>(projected[i].x - corners[i].x);
            const double dy = static_cast<double>(projected[i].y - corners[i].y);
            sumSq += dx * dx + dy * dy;
        }
        const double rms = std::sqrt(sumSq / static_cast<double>(corners.size()));
        if (rms > policy.maxHomographyRmsPx) {
            return false;
        }
    }
    return true;
}

} // namespace

CheckerboardTargetDetector::CheckerboardTargetDetector(int rows, int cols, float squareSizeMeters,
                                                       CheckerboardDetectionPolicy policy)
    : rows_(rows), cols_(cols), squareSizeMeters_(squareSizeMeters), policy_(policy) {}

const char *CheckerboardTargetDetector::id() const {
    return "checkerboard";
}

core::CaptureRequirements CheckerboardTargetDetector::captureRequirements() const {
    return {.policy = core::CaptureRequirements::Policy::MultiFrame, .minFrames = 10};
}

core::FrameObservations CheckerboardTargetDetector::detect(const cv::Mat &image,
                                                           const std::string &frameId) const {
    core::FrameObservations out{};
    out.frameId = frameId;
    out.imageWidth = image.cols;
    out.imageHeight = image.rows;

    if (image.empty()) {
        return out;
    }

    cv::Mat gray{};
    if (image.channels() == 1) {
        gray = image;
    } else {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    std::vector<cv::Point2f> corners{};
    const cv::Size patternSize(cols_, rows_);

    // Prefer the more robust sector-based detector, then fallback to classic.
    const int sbFlags =
        cv::CALIB_CB_EXHAUSTIVE | cv::CALIB_CB_ACCURACY | cv::CALIB_CB_NORMALIZE_IMAGE;
    bool found = cv::findChessboardCornersSB(gray, patternSize, corners, sbFlags);
    if (!found) {
        const int classicFlags =
            cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE | cv::CALIB_CB_FAST_CHECK;
        found = cv::findChessboardCorners(gray, patternSize, corners, classicFlags);
        if (found) {
            cv::cornerSubPix(
                gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
                cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.001));
        }
    }
    if (!found) {
        core::log(core::LogLevel::Trace, "target.checkerboard: frame=" + frameId + " found=false");
        return out;
    }

    if (!validateCheckerboardGeometry(corners, rows_, cols_, policy_)) {
        core::log(core::LogLevel::Trace,
                  "target.checkerboard: frame=" + frameId + " geometry_rejected");
        return out;
    }

    out.keypoints.reserve(corners.size());
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const int row = static_cast<int>(i) / cols_;
        const int col = static_cast<int>(i) % cols_;
        out.keypoints.push_back(
            {.pointId = static_cast<int>(i),
             .pixel = {.x = corners[i].x, .y = corners[i].y},
             .pointInTarget = {.x = static_cast<double>(col) * squareSizeMeters_,
                               .y = static_cast<double>(row) * squareSizeMeters_,
                               .z = 0.0},
             .confidence = 1.0});
    }
    core::log(core::LogLevel::Trace,
              "target.checkerboard: frame=" + frameId +
                  " found=true keypoints=" + std::to_string(out.keypoints.size()));

    return out;
}

/**
 * Fails only when there are no usable detections. @c minFrames is a recommendation (warning in
 * orchestrator); score scales coverage by valid-frame / recommended-min.
 */
core::DetectionQuality
CheckerboardTargetDetector::evaluate(const core::ObservationSet &observations) const {
    const auto minFrames = captureRequirements().minFrames;
    std::size_t validFrames = 0;

    for (const auto &frame : observations.frames) {
        if (!frame.keypoints.empty()) {
            ++validFrames;
        }
    }

    if (observations.frames.empty()) {
        return {.valid = false, .score = 0.0, .reason = "No frames provided"};
    }
    if (validFrames == 0U) {
        return {.valid = false, .score = 0.0, .reason = "No valid checkerboard detections"};
    }

    const auto expectedPoints = static_cast<std::size_t>(rows_ * cols_);
    double coverage = 0.0;
    for (const auto &frame : observations.frames) {
        coverage +=
            static_cast<double>(frame.keypoints.size()) / static_cast<double>(expectedPoints);
    }
    coverage /= static_cast<double>(observations.frames.size());

    const double frameFactor =
        std::min(1.0, static_cast<double>(validFrames) / static_cast<double>(minFrames));
    const double score = coverage * frameFactor;

    return {.valid = true, .score = score, .reason = "ok"};
}

std::shared_ptr<core::ITargetDetector>
CheckerboardTargetDetector::cloneForParallelDetection() const {
    return std::make_shared<CheckerboardTargetDetector>(rows_, cols_, squareSizeMeters_, policy_);
}

} // namespace calib::targets
