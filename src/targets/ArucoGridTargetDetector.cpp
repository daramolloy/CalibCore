/**
 * @file ArucoGridTargetDetector.cpp
 * @brief OpenCV ArUco @c GridBoard: marker corners + board object points.
 */
#include "calib/targets/ArucoGridTargetDetector.hpp"
#include "detector_aruco_params.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

#include <opencv2/aruco.hpp>
#include <opencv2/imgproc.hpp>

namespace calib::targets {

ArucoGridTargetDetector::ArucoGridTargetDetector(int markersX, int markersY,
                                                 float markerLengthMeters,
                                                 float markerSeparationMeters)
    : markersX_(std::max(1, markersX)), markersY_(std::max(1, markersY)),
      markerLengthMeters_(markerLengthMeters),
      markerSeparationMeters_(std::max(1e-6F, markerSeparationMeters)) {}

const char *ArucoGridTargetDetector::id() const {
    return "aruco_grid";
}

core::CaptureRequirements ArucoGridTargetDetector::captureRequirements() const {
    return {.policy = core::CaptureRequirements::Policy::MultiFrame, .minFrames = 10};
}

core::FrameObservations ArucoGridTargetDetector::detect(const cv::Mat &image,
                                                        const std::string &frameId) const {
    core::FrameObservations out{};
    out.frameId = frameId;
    out.imageWidth = image.cols;
    out.imageHeight = image.rows;

    if (image.empty() || markerLengthMeters_ <= 0.F) {
        return out;
    }

    cv::Mat gray{};
    if (image.channels() == 1) {
        gray = image;
    } else {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
    const cv::Ptr<cv::aruco::GridBoard> board = cv::aruco::GridBoard::create(
        markersX_, markersY_, markerLengthMeters_, markerSeparationMeters_, dict);

    std::vector<std::vector<cv::Point2f>> markerCorners{};
    std::vector<int> markerIds{};
    const auto detectorParams =
        detail::makeRobustArucoDetectorParams(/*useAprilTagCornerRefine=*/false);
    cv::aruco::detectMarkers(gray, dict, markerCorners, markerIds, detectorParams);
    if (markerIds.empty()) {
        return out;
    }

    std::vector<std::vector<cv::Point2f>> rejected{};
    const cv::Ptr<cv::aruco::Board> boardPtr = std::static_pointer_cast<cv::aruco::Board>(board);
    cv::aruco::refineDetectedMarkers(gray, boardPtr, markerCorners, markerIds, rejected,
                                     cv::noArray(), cv::noArray(), 10.F, 3.F, true, cv::noArray(),
                                     detectorParams);

    out.keypoints.reserve(markerIds.size() * 4U);
    for (std::size_t m = 0; m < markerIds.size(); ++m) {
        const int detectedId = markerIds[m];
        int boardIdx = -1;
        for (std::size_t k = 0; k < board->ids.size(); ++k) {
            if (board->ids[k] == detectedId) {
                boardIdx = static_cast<int>(k);
                break;
            }
        }
        if (boardIdx < 0 || boardIdx >= static_cast<int>(board->objPoints.size())) {
            continue;
        }
        if (markerCorners[m].size() != 4U) {
            continue;
        }
        const auto &objs = board->objPoints[static_cast<std::size_t>(boardIdx)];
        if (objs.size() != 4U) {
            continue;
        }
        for (int c = 0; c < 4; ++c) {
            core::KeypointObservation keypoint{};
            keypoint.pointId = detectedId * 4 + c;
            keypoint.pixel.x = markerCorners[m][static_cast<std::size_t>(c)].x;
            keypoint.pixel.y = markerCorners[m][static_cast<std::size_t>(c)].y;
            keypoint.pointInTarget.x = static_cast<double>(objs[static_cast<std::size_t>(c)].x);
            keypoint.pointInTarget.y = static_cast<double>(objs[static_cast<std::size_t>(c)].y);
            keypoint.pointInTarget.z = static_cast<double>(objs[static_cast<std::size_t>(c)].z);
            keypoint.confidence = 1.0;
            out.keypoints.push_back(keypoint);
        }
    }
    return out;
}

core::DetectionQuality
ArucoGridTargetDetector::evaluate(const core::ObservationSet &observations) const {
    if (observations.frames.empty()) {
        return {.valid = false, .score = 0.0, .reason = "No frames provided"};
    }

    std::size_t validFrames = 0;
    std::size_t totalPoints = 0;
    for (const auto &frame : observations.frames) {
        if (!frame.keypoints.empty()) {
            ++validFrames;
        }
        totalPoints += frame.keypoints.size();
    }

    if (validFrames == 0 || totalPoints == 0) {
        return {.valid = false, .score = 0.0, .reason = "No valid ArUco grid detections"};
    }

    const double idealCorners = static_cast<double>(std::max(1, markersX_ * markersY_)) * 4.0;
    const double avgPointsPerFrame =
        static_cast<double>(totalPoints) / static_cast<double>(observations.frames.size());
    const double normalizedScore =
        std::min(1.0, avgPointsPerFrame / std::max(4.0, idealCorners * 0.25));
    return {.valid = true, .score = normalizedScore, .reason = "ok"};
}

std::shared_ptr<core::ITargetDetector> ArucoGridTargetDetector::cloneForParallelDetection() const {
    return std::make_shared<ArucoGridTargetDetector>(markersX_, markersY_, markerLengthMeters_,
                                                     markerSeparationMeters_);
}

} // namespace calib::targets
