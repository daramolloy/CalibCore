/**
 * @file AprilTagTargetDetector.cpp
 * @brief AprilTag board: ArUco detection, corner refinement, 3D object points from tag layout.
 */
#include "calib/targets/AprilTagTargetDetector.hpp"
#include "calib/core/Logging.hpp"
#include "detector_aruco_params.hpp"

#include <algorithm>
#include <memory>

#include <opencv2/aruco.hpp>
#include <opencv2/imgproc.hpp>

namespace calib::targets {

AprilTagTargetDetector::AprilTagTargetDetector(float tagSizeMeters, float tagSpacingMeters,
                                               int layoutColumns, int layoutRows)
    : tagSizeMeters_(tagSizeMeters), tagSpacingMeters_(tagSpacingMeters),
      layoutColumns_(std::max(1, layoutColumns)), layoutRows_(std::max(0, layoutRows)) {}

const char *AprilTagTargetDetector::id() const {
    return "apriltag";
}

core::CaptureRequirements AprilTagTargetDetector::captureRequirements() const {
    return {.policy = core::CaptureRequirements::Policy::SequenceWithDiversity, .minFrames = 10};
}

core::FrameObservations AprilTagTargetDetector::detect(const cv::Mat &image,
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

    const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    std::vector<std::vector<cv::Point2f>> markerCorners{};
    std::vector<int> markerIds{};
    const auto detectorParams =
        detail::makeRobustArucoDetectorParams(/*useAprilTagCornerRefine=*/true);
    cv::aruco::detectMarkers(gray, dict, markerCorners, markerIds, detectorParams);
    if (markerIds.empty()) {
        core::log(core::LogLevel::Trace, "target.apriltag: frame=" + frameId + " tags=0");
        return out;
    }

    // Mapping marker IDs to a synthetic planar layout keeps the solver interface
    // generic while allowing arbitrary AprilTag sets.
    const float stride = tagSizeMeters_ + tagSpacingMeters_;
    out.keypoints.reserve(markerIds.size() * 4U);
    for (std::size_t i = 0; i < markerIds.size(); ++i) {
        const int markerId = markerIds[i];
        const int gridRow = markerId / layoutColumns_;
        const int gridCol = markerId % layoutColumns_;
        if (layoutRows_ > 0 && (gridRow < 0 || gridRow >= layoutRows_)) {
            continue;
        }
        const double baseX = static_cast<double>(gridCol) * stride;
        const double baseY = static_cast<double>(gridRow) * stride;

        if (markerCorners[i].size() != 4U) {
            continue;
        }
        for (int c = 0; c < 4; ++c) {
            core::KeypointObservation keypoint{};
            keypoint.pointId = markerId * 4 + c;
            keypoint.pixel.x = markerCorners[i][static_cast<std::size_t>(c)].x;
            keypoint.pixel.y = markerCorners[i][static_cast<std::size_t>(c)].y;
            keypoint.pointInTarget.z = 0.0;
            switch (c) {
            case 0:
                keypoint.pointInTarget.x = baseX;
                keypoint.pointInTarget.y = baseY;
                break;
            case 1:
                keypoint.pointInTarget.x = baseX + tagSizeMeters_;
                keypoint.pointInTarget.y = baseY;
                break;
            case 2:
                keypoint.pointInTarget.x = baseX + tagSizeMeters_;
                keypoint.pointInTarget.y = baseY + tagSizeMeters_;
                break;
            default:
                keypoint.pointInTarget.x = baseX;
                keypoint.pointInTarget.y = baseY + tagSizeMeters_;
                break;
            }
            keypoint.confidence = 1.0;
            out.keypoints.push_back(keypoint);
        }
    }
    core::log(core::LogLevel::Trace, "target.apriltag: frame=" + frameId +
                                         " tags=" + std::to_string(markerIds.size()) +
                                         " keypoints=" + std::to_string(out.keypoints.size()));
    return out;
}

core::DetectionQuality
AprilTagTargetDetector::evaluate(const core::ObservationSet &observations) const {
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
        return {.valid = false, .score = 0.0, .reason = "No valid AprilTag detections"};
    }

    const double avgPointsPerFrame =
        static_cast<double>(totalPoints) / static_cast<double>(observations.frames.size());
    const double normalizedScore = std::min(1.0, avgPointsPerFrame / 40.0);
    return {.valid = true, .score = normalizedScore, .reason = "ok"};
}

std::shared_ptr<core::ITargetDetector> AprilTagTargetDetector::cloneForParallelDetection() const {
    return std::make_shared<AprilTagTargetDetector>(tagSizeMeters_, tagSpacingMeters_,
                                                    layoutColumns_, layoutRows_);
}

} // namespace calib::targets
