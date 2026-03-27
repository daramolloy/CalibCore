/**
 * @file ReprojectionMetrics.cpp
 */
#include "calib/core/ReprojectionMetrics.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_set>

#include <opencv2/calib3d.hpp>

namespace calib::core {
namespace {

void rotateObjectToCamera(const Vec3 &angleAxis, const Vec3 &pTarget, const Vec3 &t, Vec3 &pCam) {
    cv::Mat rvec(3, 1, CV_64F);
    rvec.at<double>(0) = angleAxis.x;
    rvec.at<double>(1) = angleAxis.y;
    rvec.at<double>(2) = angleAxis.z;
    cv::Mat R{};
    cv::Rodrigues(rvec, R);
    cv::Mat p0(3, 1, CV_64F);
    p0.at<double>(0) = pTarget.x;
    p0.at<double>(1) = pTarget.y;
    p0.at<double>(2) = pTarget.z;
    cv::Mat pc = R * p0;
    pCam.x = pc.at<double>(0) + t.x;
    pCam.y = pc.at<double>(1) + t.y;
    pCam.z = pc.at<double>(2) + t.z;
}

double percentileSorted(const std::vector<double> &sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    p = std::clamp(p, 0.0, 1.0);
    const std::size_t n = sorted.size();
    const std::size_t idx = static_cast<std::size_t>(std::floor(p * static_cast<double>(n - 1)));
    return sorted[idx];
}

double medianSorted(const std::vector<double> &sorted) {
    if (sorted.empty()) {
        return 0.0;
    }
    const std::size_t n = sorted.size();
    if (n % 2U == 1U) {
        return sorted[n / 2];
    }
    return 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
}

} // namespace

ReprojectionErrorDistribution computeReprojectionErrorDistribution(
    const ObservationSet &observations, const CalibrationResult &result,
    const ProjectionModelAdapter &projection, const std::string &targetType) {
    ReprojectionErrorDistribution out{};
    if (!projection.project || result.frameDiagnostics.empty()) {
        return out;
    }

    const bool isDoE = (targetType == "doe");
    std::vector<FrameObservations> usable{};
    usable.reserve(observations.frames.size());
    for (const auto &f : observations.frames) {
        if (f.keypoints.size() >= 4U) {
            usable.push_back(f);
        }
    }
    const std::size_t minFrames = isDoE ? 1U : 2U;
    if (usable.size() < minFrames || usable.size() != result.frameDiagnostics.size()) {
        return out;
    }

    std::vector<double> allErrs{};
    out.perFrameMeanAbsPx.reserve(usable.size());

    for (std::size_t fi = 0; fi < usable.size(); ++fi) {
        const auto &frame = usable[fi];
        const auto &fd = result.frameDiagnostics[fi];
        std::vector<double> frameErrs{};
        frameErrs.reserve(frame.keypoints.size());
        double sumAbs = 0.0;
        for (const auto &kp : frame.keypoints) {
            Vec3 pCam{};
            rotateObjectToCamera(fd.angleAxis, kp.pointInTarget, fd.translation, pCam);
            const Vec2 proj = projection.project(pCam, result.parameters);
            const double dx = proj.x - kp.pixel.x;
            const double dy = proj.y - kp.pixel.y;
            const double err = std::sqrt(dx * dx + dy * dy);
            frameErrs.push_back(err);
            allErrs.push_back(err);
            sumAbs += err;
        }
        const double meanAbs =
            frameErrs.empty() ? 0.0 : sumAbs / static_cast<double>(frameErrs.size());
        out.perFrameMeanAbsPx.push_back(meanAbs);
    }

    if (allErrs.empty()) {
        return out;
    }

    out.valid = true;
    out.totalPoints = allErrs.size();
    out.frameCount = usable.size();
    out.minAbsPx = *std::min_element(allErrs.begin(), allErrs.end());
    out.maxAbsPx = *std::max_element(allErrs.begin(), allErrs.end());
    out.meanAbsPx =
        std::accumulate(allErrs.begin(), allErrs.end(), 0.0) / static_cast<double>(allErrs.size());

    double sumSq = 0.0;
    for (double e : allErrs) {
        sumSq += e * e;
    }
    out.rmsPx = std::sqrt(sumSq / static_cast<double>(allErrs.size()));

    double var = 0.0;
    for (double e : allErrs) {
        const double d = e - out.meanAbsPx;
        var += d * d;
    }
    out.stdDevAbsPx =
        allErrs.size() > 1 ? std::sqrt(var / static_cast<double>(allErrs.size() - 1)) : 0.0;

    std::vector<double> sorted = allErrs;
    std::sort(sorted.begin(), sorted.end());
    out.medianAbsPx = medianSorted(sorted);
    out.p90AbsPx = percentileSorted(sorted, 0.90);
    out.p95AbsPx = percentileSorted(sorted, 0.95);
    out.p99AbsPx = percentileSorted(sorted, 0.99);

    return out;
}

RectilinearFovDegrees computePinholeRectilinearFovDegrees(double fx, double fy, double cx,
                                                          double cy, double skew, int imageWidth,
                                                          int imageHeight,
                                                          std::string *skewWarning) {
    RectilinearFovDegrees out{};
    if (!(fx > 1e-9 && fy > 1e-9) || imageWidth <= 1 || imageHeight <= 1) {
        return out;
    }
    if (std::abs(skew) >= 1e-6 && skewWarning != nullptr) {
        *skewWarning = "FOV from OpenCV calibrationMatrixValues (skew accounted for in K).";
    }

    cv::Matx33d K(fx, skew, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
    double fovxDeg = 0.0;
    double fovyDeg = 0.0;
    double focalLengthPx = 0.0;
    cv::Point2d principalPoint{};
    double aspectRatio = 0.0;
    cv::calibrationMatrixValues(K, cv::Size(imageWidth, imageHeight), 0.0, 0.0, fovxDeg, fovyDeg,
                                focalLengthPx, principalPoint, aspectRatio);
    out.horizontal = fovxDeg;
    out.vertical = fovyDeg;

    const double W = static_cast<double>(imageWidth);
    const double H = static_cast<double>(imageHeight);
    const double halfDiagPx = 0.5 * std::sqrt((W - 1.0) * (W - 1.0) + (H - 1.0) * (H - 1.0));
    const double fAvg = 0.5 * (fx + fy);
    const double diagRad = 2.0 * std::atan(halfDiagPx / std::max(1e-9, fAvg));
    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    out.diagonal = diagRad * kRadToDeg;
    out.applicable = true;
    (void)focalLengthPx;
    (void)aspectRatio;
    return out;
}

bool isRectilinearFovReportingApplicable(const std::string &cameraModelId) {
    static const std::unordered_set<std::string> k{
        "pinhole",         "brown_conrady",       "brown_conrady_thin_prism", "pinhole_radtan_dual",
        "radial_poly_cam", "division_distortion", "pinhole_radial_symmetric", "rational_function"};
    return k.count(cameraModelId) > 0;
}

} // namespace calib::core
