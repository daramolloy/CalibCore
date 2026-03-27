/**
 * @file detector_aruco_params.hpp
 * @brief Shared OpenCV ArUco @c DetectorParameters preset for Charuco and AprilTag targets.
 *
 * Tuned for stability under exposure variation; optional AprilTag-specific corner refinement.
 */
#pragma once

#include <opencv2/aruco.hpp>

namespace calib::targets::detail {

/** Factory for detector parameters used by Charuco and AprilTag pipelines. */
inline cv::Ptr<cv::aruco::DetectorParameters>
makeRobustArucoDetectorParams(bool useAprilTagCornerRefine) {
    cv::Ptr<cv::aruco::DetectorParameters> p = cv::aruco::DetectorParameters::create();
    // Subpixel-style thresholds — more stable under exposure change than defaults
    p->adaptiveThreshWinSizeMin = 3;
    p->adaptiveThreshWinSizeMax = 23;
    p->adaptiveThreshWinSizeStep = 10;
    p->adaptiveThreshConstant = 7;
    p->minMarkerPerimeterRate = 0.02;
    p->maxMarkerPerimeterRate = 4.0;
    p->polygonalApproxAccuracyRate = 0.03;
    p->minCornerDistanceRate = 0.05;
    p->minDistanceToBorder = 3;
    p->minMarkerDistanceRate = 0.05;
    p->cornerRefinementMethod = useAprilTagCornerRefine ? cv::aruco::CORNER_REFINE_APRILTAG
                                                        : cv::aruco::CORNER_REFINE_SUBPIX;
    p->cornerRefinementWinSize = 5;
    p->cornerRefinementMaxIterations = 30;
    p->cornerRefinementMinAccuracy = 0.01;
    return p;
}

} // namespace calib::targets::detail
