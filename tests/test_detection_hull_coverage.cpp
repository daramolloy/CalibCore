/**
 * @file test_detection_hull_coverage.cpp
 * @brief Unit tests for @ref calib::core::evaluateDetectionHullImageCoverage.
 */
#include <cassert>
#include <string>

#include "calib/core/DetectionPipeline.hpp"

int main() {
    using calib::core::evaluateDetectionHullImageCoverage;
    using calib::core::FrameObservations;
    using calib::core::KeypointObservation;
    using calib::core::ObservationSet;

    ObservationSet obs{};
    obs.frames.resize(1);
    FrameObservations &f = obs.frames[0];
    f.frameId = "frame_a";
    f.imageWidth = 100;
    f.imageHeight = 100;

    auto addSquare = [&](double x0, double y0, double side) {
        f.keypoints.clear();
        f.keypoints.push_back(KeypointObservation{.pointId = 0, .pixel = {x0, y0}});
        f.keypoints.push_back(KeypointObservation{.pointId = 1, .pixel = {x0 + side, y0}});
        f.keypoints.push_back(KeypointObservation{.pointId = 2, .pixel = {x0 + side, y0 + side}});
        f.keypoints.push_back(KeypointObservation{.pointId = 3, .pixel = {x0, y0 + side}});
    };

    // Small central square: hull area 400 vs 10000 = 0.04
    addSquare(40.0, 40.0, 20.0);
    std::optional<std::string> failHigh = evaluateDetectionHullImageCoverage(obs, 0.8);
    assert(failHigh.has_value());
    assert(failHigh->find("point_hull_image_area:") == 0);
    assert(!evaluateDetectionHullImageCoverage(obs, 0.03).has_value());

    // Corners of image: hull ~ full frame
    addSquare(0.0, 0.0, 99.0);
    assert(!evaluateDetectionHullImageCoverage(obs, 0.8).has_value());

    assert(!evaluateDetectionHullImageCoverage(obs, 0.0).has_value());

    f.keypoints.resize(2);
    f.keypoints[0] = KeypointObservation{.pointId = 0, .pixel = {0.0, 0.0}};
    f.keypoints[1] = KeypointObservation{.pointId = 1, .pixel = {10.0, 10.0}};
    std::optional<std::string> failFew = evaluateDetectionHullImageCoverage(obs, 0.1);
    assert(failFew.has_value());
    assert(failFew->find("need >= 3") != std::string::npos);

    return 0;
}
