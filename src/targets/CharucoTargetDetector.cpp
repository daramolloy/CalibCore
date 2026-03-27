/**
 * @file CharucoTargetDetector.cpp
 * @brief ChArUco: ArUco markers + interpolated chessboard corners (OpenCV Charuco API).
 */
#include "calib/targets/CharucoTargetDetector.hpp"
#include "detector_aruco_params.hpp"

#include <algorithm>
#include <memory>

#include <opencv2/aruco.hpp>
#include <opencv2/aruco/charuco.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace calib::targets {

CharucoTargetDetector::CharucoTargetDetector(int rows, int cols, float squareSizeMeters,
                                             float markerSizeMeters)
    : rows_(rows), cols_(cols), squareSizeMeters_(squareSizeMeters),
      markerSizeMeters_(markerSizeMeters) {}

const char *CharucoTargetDetector::id() const {
    return "charuco";
}

core::CaptureRequirements CharucoTargetDetector::captureRequirements() const {
    return {.policy = core::CaptureRequirements::Policy::MultiFrame, .minFrames = 12};
}

core::FrameObservations CharucoTargetDetector::detect(const cv::Mat &image,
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

    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
    const auto board = cv::aruco::CharucoBoard::create(cols_ + 1, rows_ + 1, squareSizeMeters_,
                                                       markerSizeMeters_, dict);

    std::vector<std::vector<cv::Point2f>> markerCorners{};
    std::vector<int> markerIds{};
    const auto detectorParams =
        detail::makeRobustArucoDetectorParams(/*useAprilTagCornerRefine=*/false);
    cv::aruco::detectMarkers(gray, dict, markerCorners, markerIds, detectorParams);
    if (markerIds.empty()) {
        return out;
    }

    // Reconcile markers with board geometry (reduces ID swaps / outliers).
    std::vector<std::vector<cv::Point2f>> rejected{};
    const cv::Ptr<cv::aruco::Board> boardPtr = std::static_pointer_cast<cv::aruco::Board>(board);
    cv::aruco::refineDetectedMarkers(gray, boardPtr, markerCorners, markerIds, rejected,
                                     cv::noArray(), cv::noArray(), 10.F, 3.F, true, cv::noArray(),
                                     detectorParams);

    cv::Mat charucoCorners{};
    cv::Mat charucoIds{};
    cv::aruco::interpolateCornersCharuco(markerCorners, markerIds, gray, board, charucoCorners,
                                         charucoIds);
    if (charucoIds.total() == 0 || charucoCorners.total() == 0) {
        return out;
    }

    // Subpixel refinement on interpolated ChArUco corners (standard practice for accuracy).
    std::vector<cv::Point2f> refined{};
    refined.reserve(static_cast<std::size_t>(charucoCorners.rows));
    for (int i = 0; i < charucoCorners.rows; ++i) {
        refined.push_back(charucoCorners.at<cv::Point2f>(i, 0));
    }
    const cv::TermCriteria criteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 40, 0.001);
    cv::cornerSubPix(gray, refined, cv::Size(5, 5), cv::Size(-1, -1), criteria);
    for (int i = 0; i < charucoCorners.rows && i < static_cast<int>(refined.size()); ++i) {
        charucoCorners.at<cv::Point2f>(i, 0) = refined[static_cast<std::size_t>(i)];
    }

    const auto &boardCorners = board->chessboardCorners;
    out.keypoints.reserve(charucoIds.total());
    for (int i = 0; i < charucoIds.rows; ++i) {
        const int pointId = charucoIds.at<int>(i, 0);
        if (pointId < 0 || static_cast<std::size_t>(pointId) >= boardCorners.size()) {
            continue;
        }
        const auto &px = charucoCorners.at<cv::Point2f>(i, 0);
        const auto &p3 = boardCorners[static_cast<std::size_t>(pointId)];
        core::KeypointObservation keypoint{};
        keypoint.pointId = pointId;
        keypoint.pixel.x = px.x;
        keypoint.pixel.y = px.y;
        keypoint.pointInTarget.x = p3.x;
        keypoint.pointInTarget.y = p3.y;
        keypoint.pointInTarget.z = p3.z;
        keypoint.confidence = 1.0;
        out.keypoints.push_back(keypoint);
    }
    return out;
}

core::DetectionQuality
CharucoTargetDetector::evaluate(const core::ObservationSet &observations) const {
    const auto minFrames = captureRequirements().minFrames;
    std::size_t validFrames = 0;
    const auto expectedPoints = static_cast<std::size_t>(std::max(0, rows_) * std::max(0, cols_));
    double coverage = 0.0;

    for (const auto &frame : observations.frames) {
        if (!frame.keypoints.empty()) {
            ++validFrames;
        }
        if (expectedPoints > 0) {
            coverage +=
                static_cast<double>(frame.keypoints.size()) / static_cast<double>(expectedPoints);
        }
    }

    if (observations.frames.empty()) {
        return {.valid = false, .score = 0.0, .reason = "No frames provided"};
    }

    coverage /= static_cast<double>(observations.frames.size());
    if (validFrames == 0U) {
        return {.valid = false, .score = 0.0, .reason = "No valid Charuco detections"};
    }

    const double frameFactor =
        std::min(1.0, static_cast<double>(validFrames) / static_cast<double>(minFrames));
    const double score = coverage * frameFactor;

    return {.valid = true, .score = score, .reason = "ok"};
}

std::shared_ptr<core::ITargetDetector> CharucoTargetDetector::cloneForParallelDetection() const {
    return std::make_shared<CharucoTargetDetector>(rows_, cols_, squareSizeMeters_,
                                                   markerSizeMeters_);
}

} // namespace calib::targets
