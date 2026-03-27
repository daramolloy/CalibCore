/**
 * @file CalibrationVisualization.cpp
 * @brief Debug overlays, coverage map, and field-angle diagnostic charts for the application.
 */
#include "CalibrationVisualization.hpp"
#include "FieldAngleChart.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "calib/core/interfaces/ICameraModel.hpp"

namespace calib::app::viz {

namespace {

/** BGR: residual magnitude — cool (good) → warm (bad). */
cv::Scalar residualVectorColor(double errPx) {
    if (!std::isfinite(errPx) || errPx <= 0.0) {
        return cv::Scalar(200, 220, 180);
    }
    if (errPx < 0.35) {
        return cv::Scalar(220, 240, 120);
    }
    if (errPx < 0.75) {
        return cv::Scalar(180, 220, 60);
    }
    if (errPx < 1.5) {
        return cv::Scalar(60, 200, 240);
    }
    if (errPx < 3.0) {
        return cv::Scalar(40, 140, 255);
    }
    return cv::Scalar(40, 40, 255);
}

/** Dark semi-transparent strip at the top so debug labels stay readable (BGR). */
void blendTopLabelBand(cv::Mat &img, int bandH, double alpha) {
    if (bandH <= 0 || bandH > img.rows) {
        return;
    }
    cv::Mat roi = img(cv::Rect(0, 0, img.cols, bandH));
    cv::Mat tint(roi.size(), CV_8UC3, cv::Scalar(22, 26, 34));
    cv::addWeighted(roi, 1.0 - alpha, tint, alpha, 0.0, roi);
}

/** Optional bottom strip for legends (same idea as @ref blendTopLabelBand). */
void blendBottomLabelBand(cv::Mat &img, int bandH, double alpha) {
    if (bandH <= 0 || bandH > img.rows) {
        return;
    }
    cv::Mat roi = img(cv::Rect(0, img.rows - bandH, img.cols, bandH));
    cv::Mat tint(roi.size(), CV_8UC3, cv::Scalar(22, 26, 34));
    cv::addWeighted(roi, 1.0 - alpha, tint, alpha, 0.0, roi);
}

void drawLegendBlock(cv::Mat &img, int x, int baseLine, const cv::Scalar &swatchColor,
                     const std::string &text, const cv::Scalar &textColor) {
    const int sq = 10;
    const int top = baseLine - sq + 1;
    cv::rectangle(img, cv::Rect(x, top, sq, sq), swatchColor, -1, cv::LINE_AA);
    cv::rectangle(img, cv::Rect(x, top, sq, sq), cv::Scalar(240, 240, 245), 1, cv::LINE_AA);
    cv::putText(img, text, cv::Point(x + sq + 8, baseLine), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                textColor, 1, cv::LINE_AA);
}

/** Matches @c packLatticePointId in @c DoETargetDetector.cpp. */
constexpr int kDoeLatticeBias = 16384;
inline void unpackDoeLatticePointId(int pid, int &r, int &c) {
    const int ri = (pid >> 15) & 0x7FFF;
    const int ci = pid & 0x7FFF;
    r = ri - kDoeLatticeBias;
    c = ci - kDoeLatticeBias;
}

cv::Point toCvPoint(const calib::core::Vec2 &p) {
    return cv::Point(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
}

/** Planar grid edges (checkerboard / circular): row-major @a pointId. */
void drawPlanarGridEdges(cv::Mat &img, const calib::core::FrameObservations &obs, int rows,
                         int cols, const cv::Scalar &color, int thickness) {
    const int n = static_cast<int>(obs.keypoints.size());
    if (rows <= 0 || cols <= 0 || n != rows * cols) {
        return;
    }
    auto pixAt = [&](int idx) -> cv::Point {
        return toCvPoint(obs.keypoints[static_cast<std::size_t>(idx)].pixel);
    };
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            const int i = r * cols + c;
            cv::line(img, pixAt(i), pixAt(i + 1), color, thickness, cv::LINE_AA);
        }
    }
    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int i = r * cols + c;
            cv::line(img, pixAt(i), pixAt(i + cols), color, thickness, cv::LINE_AA);
        }
    }
}

cv::Scalar aprilTagColorBgr(int markerId) {
    const std::uint32_t u = static_cast<std::uint32_t>(markerId) * 2654435761u;
    const int b = static_cast<int>(80 + (u & 0x7Fu));
    const int g = static_cast<int>(100 + ((u >> 8) & 0x7Fu));
    const int r = static_cast<int>(120 + ((u >> 16) & 0x7Fu));
    return cv::Scalar(b, g, r);
}

void drawAprilTagMarkerOutlines(cv::Mat &img, const calib::core::FrameObservations &obs) {
    std::unordered_map<int, std::array<cv::Point2f, 4>> byMarker{};
    for (const auto &kp : obs.keypoints) {
        const int mid = kp.pointId / 4;
        const int corner = kp.pointId % 4;
        if (corner < 0 || corner >= 4) {
            continue;
        }
        byMarker[mid][static_cast<std::size_t>(corner)] =
            cv::Point2f(static_cast<float>(kp.pixel.x), static_cast<float>(kp.pixel.y));
    }
    for (const auto &e : byMarker) {
        const int mid = e.first;
        const auto &corners = e.second;
        std::vector<cv::Point> pts{};
        pts.reserve(4);
        for (int i = 0; i < 4; ++i) {
            pts.emplace_back(static_cast<int>(std::lround(corners[static_cast<std::size_t>(i)].x)),
                             static_cast<int>(std::lround(corners[static_cast<std::size_t>(i)].y)));
        }
        const cv::Scalar col = aprilTagColorBgr(mid);
        cv::polylines(img, pts, true, col, 2, cv::LINE_AA);
        double cx = 0.0;
        double cy = 0.0;
        for (const auto &p : pts) {
            cx += p.x;
            cy += p.y;
        }
        cx /= 4.0;
        cy /= 4.0;
        const std::string lab = "id " + std::to_string(mid);
        cv::putText(img, lab, cv::Point(static_cast<int>(cx) - 12, static_cast<int>(cy)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv::LINE_AA);
    }
}

void drawCharucoPointIds(cv::Mat &img, const calib::core::FrameObservations &obs) {
    const cv::Scalar txt(255, 255, 220);
    for (const auto &kp : obs.keypoints) {
        if (kp.pointId < 0) {
            continue;
        }
        const cv::Point p = toCvPoint(kp.pixel);
        cv::putText(img, std::to_string(kp.pointId), cv::Point(p.x + 4, p.y - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.35, txt, 1, cv::LINE_AA);
    }
}

void drawDoeLatticeOverlay(cv::Mat &img, const calib::core::FrameObservations &obs) {
    const cv::Scalar edgeCol(200, 180, 255);
    const cv::Scalar labelCol(220, 240, 255);
    std::map<std::pair<int, int>, cv::Point> lattice{};
    for (const auto &kp : obs.keypoints) {
        int r = 0;
        int c = 0;
        unpackDoeLatticePointId(kp.pointId, r, c);
        lattice[{r, c}] = toCvPoint(kp.pixel);
    }
    static const int dr[2] = {1, 0};
    static const int dc[2] = {0, 1};
    const bool showLabels = obs.keypoints.size() <= 400;
    for (const auto &e : lattice) {
        const int r = e.first.first;
        const int c = e.first.second;
        const cv::Point p = e.second;
        for (int k = 0; k < 2; ++k) {
            auto it = lattice.find({r + dr[k], c + dc[k]});
            if (it != lattice.end()) {
                cv::line(img, p, it->second, edgeCol, 1, cv::LINE_AA);
            }
        }
        if (showLabels) {
            std::ostringstream os{};
            os << '(' << c << ',' << r << ')';
            cv::putText(img, os.str(), cv::Point(p.x + 3, p.y - 3), cv::FONT_HERSHEY_SIMPLEX, 0.32,
                        labelCol, 1, cv::LINE_AA);
        }
    }
}

/**
 * Target-specific underlay drawn before residuals (thin grid / tag outlines / DoE lattice).
 * @param gridRows, gridCols from run config (inner corners for checkerboard; rows×cols dots for
 * circular).
 */
void drawTargetSpecificUnderlay(cv::Mat &img, const calib::core::FrameObservations &obs,
                                const std::string &targetId, int gridRows, int gridCols) {
    if (obs.keypoints.empty()) {
        return;
    }
    const cv::Scalar kGridColor(210, 230, 255);

    if (targetId == "checkerboard") {
        drawPlanarGridEdges(img, obs, gridRows, gridCols, kGridColor, 1);
        return;
    }
    if (targetId == "circular") {
        drawPlanarGridEdges(img, obs, gridRows, gridCols, kGridColor, 1);
        return;
    }
    if (targetId == "asymmetric_circles") {
        drawPlanarGridEdges(img, obs, gridRows, gridCols, kGridColor, 1);
        return;
    }
    if (targetId == "apriltag") {
        drawAprilTagMarkerOutlines(img, obs);
        return;
    }
    if (targetId == "charuco") {
        if (obs.keypoints.size() <= 200) {
            drawCharucoPointIds(img, obs);
        }
        return;
    }
    if (targetId == "aruco_grid") {
        drawAprilTagMarkerOutlines(img, obs);
        return;
    }
    if (targetId == "doe") {
        drawDoeLatticeOverlay(img, obs);
    }
}

} // namespace

/** Replace path separators and reserved characters for safe overlay filenames. */
std::string sanitizeFilename(std::string name) {
    for (char &c : name) {
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '\"' || c == '<' ||
            c == '>' || c == '|') {
            c = '_';
        }
    }
    return name;
}

/** Drop a trailing image extension so we do not write e.g. @c frame.png.png. */
std::string stripImageFilenameExtension(std::string name) {
    static const char *kExts[] = {".png",  ".jpg",  ".jpeg", ".bmp", ".tif",  ".tiff", ".webp",
                                  ".heic", ".HEIC", ".PNG",  ".JPG", ".JPEG", ".BMP",  ".WEBP"};
    for (const char *ext : kExts) {
        const std::size_t n = std::strlen(ext);
        if (name.size() >= n && name.compare(name.size() - n, n, ext) == 0) {
            name.resize(name.size() - n);
            break;
        }
    }
    return name;
}

/** Field-of-view metrics in degrees (used for diagnostic plots). */
struct FoVMetrics {
    double leftDeg{0.0};
    double rightDeg{0.0};
    double topDeg{0.0};
    double bottomDeg{0.0};
    double horizontalDeg{0.0};
    double verticalDeg{0.0};
};

double vecNorm(const calib::core::Vec3 &v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

calib::core::Vec3 normalizeVec(const calib::core::Vec3 &v) {
    const double n = vecNorm(v);
    if (n <= 1e-12 || !std::isfinite(n)) {
        return {.x = 0.0, .y = 0.0, .z = 1.0};
    }
    return {.x = v.x / n, .y = v.y / n, .z = v.z / n};
}

double angleBetweenDeg(const calib::core::Vec3 &a, const calib::core::Vec3 &b) {
    const auto an = normalizeVec(a);
    const auto bn = normalizeVec(b);
    const double d = std::clamp(an.x * bn.x + an.y * bn.y + an.z * bn.z, -1.0, 1.0);
    return std::acos(d) * (180.0 / M_PI);
}

/** Approximate horizontal/vertical FOV from unprojecting image border midpoints. */
FoVMetrics computeFoVMetrics(const calib::core::ICameraModel &cameraModel,
                             const calib::core::ParameterBlock &params, int imageW, int imageH) {
    const double cx = static_cast<double>(imageW - 1) * 0.5;
    const double cy = static_cast<double>(imageH - 1) * 0.5;
    const calib::core::Vec3 axis{.x = 0.0, .y = 0.0, .z = 1.0};

    const auto rayL = cameraModel.unproject({.x = 0.0, .y = cy}, params);
    const auto rayR =
        cameraModel.unproject({.x = static_cast<double>(imageW - 1), .y = cy}, params);
    const auto rayT = cameraModel.unproject({.x = cx, .y = 0.0}, params);
    const auto rayB =
        cameraModel.unproject({.x = cx, .y = static_cast<double>(imageH - 1)}, params);

    FoVMetrics fov{};
    fov.leftDeg = angleBetweenDeg(axis, rayL);
    fov.rightDeg = angleBetweenDeg(axis, rayR);
    fov.topDeg = angleBetweenDeg(axis, rayT);
    fov.bottomDeg = angleBetweenDeg(axis, rayB);
    fov.horizontalDeg = fov.leftDeg + fov.rightDeg;
    fov.verticalDeg = fov.topDeg + fov.bottomDeg;
    return fov;
}

/** Per-frame overlays, coverage map, field-angle and resolution diagnostics, @c report.txt. */
void writeVisualizationArtifacts(const std::string &vizDir,
                                 const std::vector<std::pair<std::string, cv::Mat>> &frames,
                                 const std::vector<calib::core::FrameObservations> &detections,
                                 const calib::core::DetectionQuality &quality, int expectedPerFrame,
                                 const calib::core::CalibrationResult &result,
                                 const std::shared_ptr<calib::core::ICameraModel> &cameraModel,
                                 const std::string &targetId, int gridRows, int gridCols) {
    if (frames.empty() || frames.size() != detections.size()) {
        return;
    }

    std::filesystem::create_directories(vizDir);
    std::ofstream report(vizDir + "/report.txt", std::ios::binary);
    std::ofstream csv(vizDir + "/per_frame_counts.csv", std::ios::binary);
    std::ofstream coveragePointsCsv(vizDir + "/coverage_points.csv", std::ios::binary);
    csv << "frame_id,keypoints_detected,expected,coverage\n";
    coveragePointsCsv << "frame_id,x_px,y_px,image_w,image_h\n";

    std::size_t validFrames = 0;
    int maxW = 0;
    int maxH = 0;
    for (const auto &[_, img] : frames) {
        maxW = std::max(maxW, img.cols);
        maxH = std::max(maxH, img.rows);
    }
    std::unordered_map<std::string, calib::core::FrameDiagnostics> diagByFrame{};
    for (const auto &fd : result.frameDiagnostics) {
        diagByFrame[fd.frameId] = fd;
    }

    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto &frameId = frames[i].first;
        const auto &image = frames[i].second;
        const auto &obs = detections[i];
        if (!obs.keypoints.empty()) {
            ++validFrames;
        }

        cv::Mat overlay = image.clone();
        drawTargetSpecificUnderlay(overlay, obs, targetId, gridRows, gridCols);
        const int expected =
            expectedPerFrame > 0 ? expectedPerFrame : static_cast<int>(obs.keypoints.size());
        const double coverageScore =
            expected > 0 ? static_cast<double>(obs.keypoints.size()) / expected : 0.0;
        const bool good = expected > 0
                              ? (static_cast<int>(obs.keypoints.size()) >= expected * 7 / 10)
                              : !obs.keypoints.empty();
        const cv::Scalar detColor = good ? cv::Scalar(0, 230, 80) : cv::Scalar(0, 60, 255);

        const auto diagIt = diagByFrame.find(frameId);
        const bool haveDiag = diagIt != diagByFrame.end();
        const bool canDrawModel = static_cast<bool>(cameraModel) && result.converged && haveDiag;

        // BGR: model reprojection, principal point, DoE (0,0) ray.
        const cv::Scalar kModelFill(0, 140, 255);
        const cv::Scalar kModelOutline(220, 245, 255);
        const cv::Scalar kPrincipalPointColor(0, 255, 255);
        const cv::Scalar kDoeCenterRayColor(255, 80, 255);
        const cv::Scalar kDebugLabel(235, 245, 255);
        const cv::Scalar kDebugLabelMuted(170, 185, 200);

        constexpr int kTopLabelBandPx = 56;
        constexpr int kBottomLegendBandPx = 34;
        blendTopLabelBand(overlay, kTopLabelBandPx, 0.42);
        if (canDrawModel) {
            blendBottomLabelBand(overlay, kBottomLegendBandPx, 0.38);
        }

        if (canDrawModel) {
            const auto &fd = diagIt->second;
            const cv::Mat rvec =
                (cv::Mat_<double>(3, 1) << fd.angleAxis.x, fd.angleAxis.y, fd.angleAxis.z);
            cv::Mat rot{};
            cv::Rodrigues(rvec, rot);
            const cv::Mat tvec =
                (cv::Mat_<double>(3, 1) << fd.translation.x, fd.translation.y, fd.translation.z);

            for (const auto &kp : obs.keypoints) {
                const cv::Mat p = (cv::Mat_<double>(3, 1) << kp.pointInTarget.x, kp.pointInTarget.y,
                                   kp.pointInTarget.z);
                const cv::Mat pCam = rot * p + tvec;
                if (pCam.at<double>(2, 0) <= 1e-9) {
                    continue;
                }
                const calib::core::Vec3 inCam{.x = pCam.at<double>(0, 0),
                                              .y = pCam.at<double>(1, 0),
                                              .z = pCam.at<double>(2, 0)};
                const auto px = cameraModel->project(inCam, result.parameters);
                if (!std::isfinite(px.x) || !std::isfinite(px.y)) {
                    continue;
                }
                const cv::Point pd(static_cast<int>(std::lround(kp.pixel.x)),
                                   static_cast<int>(std::lround(kp.pixel.y)));
                const cv::Point pm(static_cast<int>(std::lround(px.x)),
                                   static_cast<int>(std::lround(px.y)));
                const double err = std::hypot(px.x - kp.pixel.x, px.y - kp.pixel.y);
                cv::line(overlay, pd, pm, residualVectorColor(err), 1, cv::LINE_AA);
                cv::circle(overlay, pm, 4, kModelFill, -1, cv::LINE_AA);
                cv::circle(overlay, pm, 4, kModelOutline, 1, cv::LINE_AA);
                cv::circle(overlay, pd, 5, detColor, 2, cv::LINE_AA);
                cv::circle(overlay, pd, 5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            }

            const double cx = result.parameters.intrinsics.cx;
            const double cy = result.parameters.intrinsics.cy;
            constexpr int kCrossArm = 14;
            cv::circle(overlay, cv::Point(static_cast<int>(cx), static_cast<int>(cy)), 18,
                       kPrincipalPointColor, 1, cv::LINE_AA);
            cv::line(overlay, cv::Point(static_cast<int>(cx - kCrossArm), static_cast<int>(cy)),
                     cv::Point(static_cast<int>(cx + kCrossArm), static_cast<int>(cy)),
                     kPrincipalPointColor, 2, cv::LINE_AA);
            cv::line(overlay, cv::Point(static_cast<int>(cx), static_cast<int>(cy - kCrossArm)),
                     cv::Point(static_cast<int>(cx), static_cast<int>(cy + kCrossArm)),
                     kPrincipalPointColor, 2, cv::LINE_AA);

            if (targetId == "doe") {
                const cv::Mat p0 = (cv::Mat_<double>(3, 1) << 0.0, 0.0, 1.0);
                const cv::Mat pCam0 = rot * p0 + tvec;
                if (pCam0.at<double>(2, 0) > 1e-9) {
                    const calib::core::Vec3 inCam0{.x = pCam0.at<double>(0, 0),
                                                   .y = pCam0.at<double>(1, 0),
                                                   .z = pCam0.at<double>(2, 0)};
                    const auto p0px = cameraModel->project(inCam0, result.parameters);
                    if (std::isfinite(p0px.x) && std::isfinite(p0px.y)) {
                        const cv::Point pz(static_cast<int>(std::lround(p0px.x)),
                                           static_cast<int>(std::lround(p0px.y)));
                        cv::circle(overlay, pz, 8, kDoeCenterRayColor, 2, cv::LINE_AA);
                        cv::circle(overlay, pz, 3, cv::Scalar(255, 255, 255), -1, cv::LINE_AA);
                    }
                }
            }
        } else {
            for (const auto &kp : obs.keypoints) {
                const cv::Point p(static_cast<int>(std::lround(kp.pixel.x)),
                                  static_cast<int>(std::lround(kp.pixel.y)));
                cv::circle(overlay, p, 5, detColor, 2, cv::LINE_AA);
                cv::circle(overlay, p, 5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            }
        }

        std::ostringstream label{};
        label << frameId << "   |   points " << obs.keypoints.size();
        if (expected > 0) {
            label << " / " << expected;
        }
        auto it = diagByFrame.find(frameId);
        if (it != diagByFrame.end()) {
            label << "   |   frame RMS " << std::fixed << std::setprecision(2)
                  << it->second.rmsReprojectionError << " px";
        }
        cv::putText(overlay, label.str(), cv::Point(18, 28), cv::FONT_HERSHEY_DUPLEX, 0.55,
                    kDebugLabel, 1, cv::LINE_AA);
        if (canDrawModel) {
            std::string sub =
                "Residual vectors (detected -> reprojected); colour = |error| (cool < ~1 px). "
                "Light topology underlay = target-specific grid / tags / DoE lattice.";
            cv::putText(overlay, sub, cv::Point(18, 48), cv::FONT_HERSHEY_SIMPLEX, 0.42,
                        kDebugLabelMuted, 1, cv::LINE_AA);
            int lx = 18;
            const int legBase = overlay.rows - 8;
            drawLegendBlock(overlay, lx, legBase, detColor, "detected", kDebugLabel);
            lx += 118;
            drawLegendBlock(overlay, lx, legBase, kModelFill, "reprojected", kDebugLabel);
            lx += 128;
            drawLegendBlock(overlay, lx, legBase, kPrincipalPointColor, "principal pt",
                            kDebugLabel);
            if (targetId == "doe") {
                lx += 128;
                drawLegendBlock(overlay, lx, legBase, kDoeCenterRayColor, "DoE (0,0)", kDebugLabel);
            }
        } else {
            cv::putText(overlay,
                        "Detections only (no model overlay — solve did not converge or no pose)",
                        cv::Point(18, 48), cv::FONT_HERSHEY_SIMPLEX, 0.42, kDebugLabelMuted, 1,
                        cv::LINE_AA);
        }

        const auto outName =
            vizDir + "/" + sanitizeFilename(stripImageFilenameExtension(frameId)) + ".png";
        cv::imwrite(outName, overlay);
        csv << frameId << "," << obs.keypoints.size() << "," << expected << "," << coverageScore
            << "\n";
        for (const auto &kp : obs.keypoints) {
            coveragePointsCsv << frameId << "," << kp.pixel.x << "," << kp.pixel.y << ","
                              << image.cols << "," << image.rows << "\n";
        }
    }

    {
        cv::Mat density = cv::Mat::zeros(maxH, maxW, CV_32F);
        for (const auto &obs : detections) {
            for (const auto &kp : obs.keypoints) {
                const int x = static_cast<int>(
                    std::lround(std::clamp(kp.pixel.x, 0.0, static_cast<double>(maxW - 1))));
                const int y = static_cast<int>(
                    std::lround(std::clamp(kp.pixel.y, 0.0, static_cast<double>(maxH - 1))));
                cv::circle(density, cv::Point(x, y), 22, cv::Scalar(1.0F), -1, cv::LINE_AA);
            }
        }
        cv::GaussianBlur(density, density, cv::Size(0, 0), 28.0, 28.0);
        double maxD = 0.0;
        cv::minMaxLoc(density, nullptr, &maxD);
        cv::Mat coverage;
        if (maxD <= 1e-12) {
            coverage = cv::Mat(maxH, maxW, CV_8UC3, cv::Scalar(24, 22, 20));
        } else {
            cv::Mat dNorm;
            density.convertTo(dNorm, CV_8U, 255.0 / maxD);
            cv::Mat heat;
            cv::applyColorMap(dNorm, heat, cv::COLORMAP_INFERNO);
            cv::Mat bg(maxH, maxW, CV_8UC3, cv::Scalar(22, 20, 18));
            cv::addWeighted(bg, 0.22, heat, 0.78, 0.0, coverage);
        }
        blendTopLabelBand(coverage, 52, 0.48);
        const cv::Scalar kCovTitle(248, 252, 255);
        const cv::Scalar kCovSub(175, 185, 205);
        cv::putText(coverage, "Keypoint density (all frames)", cv::Point(18, 30),
                    cv::FONT_HERSHEY_DUPLEX, 0.62, kCovTitle, 1, cv::LINE_AA);
        cv::putText(coverage, "Brighter = more stacked observations  |  Gaussian smoothing",
                    cv::Point(18, 50), cv::FONT_HERSHEY_SIMPLEX, 0.42, kCovSub, 1, cv::LINE_AA);
        cv::imwrite(vizDir + "/coverage_map.png", coverage);
    }

    FoVMetrics fov{};
    bool hasFoV = false;
    // Field-angle profiles: reprojection error and angular resolution.
    if (cameraModel) {
        const int imageW = frames.front().second.cols;
        const int imageH = frames.front().second.rows;
        fov = computeFoVMetrics(*cameraModel, result.parameters, imageW, imageH);
        hasFoV = true;

        constexpr int kAngleBinDeg = 5;
        const double maxHalfFoVDeg =
            std::max({fov.leftDeg, fov.rightDeg, fov.topDeg, fov.bottomDeg});
        const int kMaxAngleDeg = std::max(
            10, static_cast<int>(std::ceil(maxHalfFoVDeg / static_cast<double>(kAngleBinDeg)) *
                                 static_cast<double>(kAngleBinDeg)));
        const int binCount = (kMaxAngleDeg / kAngleBinDeg) + 1;
        std::vector<double> binErrorSum(static_cast<std::size_t>(binCount), 0.0);
        std::vector<double> binErrorMax(static_cast<std::size_t>(binCount), 0.0);
        std::vector<int> binCounts(static_cast<std::size_t>(binCount), 0);
        double globalMaxError = 0.0;

        for (const auto &obs : detections) {
            auto diagIt = diagByFrame.find(obs.frameId);
            if (diagIt == diagByFrame.end()) {
                continue;
            }
            const auto &fd = diagIt->second;

            cv::Mat rvec =
                (cv::Mat_<double>(3, 1) << fd.angleAxis.x, fd.angleAxis.y, fd.angleAxis.z);
            cv::Mat rot{};
            cv::Rodrigues(rvec, rot);
            const cv::Mat tvec =
                (cv::Mat_<double>(3, 1) << fd.translation.x, fd.translation.y, fd.translation.z);

            for (const auto &kp : obs.keypoints) {
                cv::Mat p = (cv::Mat_<double>(3, 1) << kp.pointInTarget.x, kp.pointInTarget.y,
                             kp.pointInTarget.z);
                const cv::Mat pCam = rot * p + tvec;
                const calib::core::Vec3 pointInCamera{.x = pCam.at<double>(0, 0),
                                                      .y = pCam.at<double>(1, 0),
                                                      .z = pCam.at<double>(2, 0)};
                if (pointInCamera.z <= 0.0) {
                    continue;
                }

                const auto px = cameraModel->project(pointInCamera, result.parameters);
                const double dx = px.x - kp.pixel.x;
                const double dy = px.y - kp.pixel.y;
                const double err = std::sqrt(dx * dx + dy * dy);
                const double radial = std::sqrt(pointInCamera.x * pointInCamera.x +
                                                pointInCamera.y * pointInCamera.y);
                const double thetaDeg = std::atan2(radial, pointInCamera.z) * (180.0 / M_PI);
                const int bi = std::clamp(static_cast<int>(std::lround(thetaDeg / kAngleBinDeg)), 0,
                                          binCount - 1);

                binErrorSum[static_cast<std::size_t>(bi)] += err;
                binErrorMax[static_cast<std::size_t>(bi)] =
                    std::max(binErrorMax[static_cast<std::size_t>(bi)], err);
                binCounts[static_cast<std::size_t>(bi)] += 1;
                globalMaxError = std::max(globalMaxError, err);
            }
        }

        std::ofstream angleCsv(vizDir + "/field_angle_error.csv", std::ios::binary);
        angleCsv << "angle_deg,error_mean_px,error_max_px,samples\n";
        for (int b = 0; b < binCount; ++b) {
            const int n = binCounts[static_cast<std::size_t>(b)];
            const double meanErr =
                n > 0 ? (binErrorSum[static_cast<std::size_t>(b)] / static_cast<double>(n)) : 0.0;
            const int angleDeg = b * kAngleBinDeg;
            angleCsv << angleDeg << "," << meanErr << ","
                     << binErrorMax[static_cast<std::size_t>(b)] << "," << n << "\n";
        }

        constexpr int kW = 1200;
        constexpr int kH = 720;
        constexpr int kYDivs = 5;
        cv::Mat chart(kH, kW, CV_8UC3);
        calib::app::chart::fillChartBackground(chart);
        const double yMax = std::max(1.0, globalMaxError * 1.1);
        const int left = calib::app::chart::measureLeftMarginForYTicks(yMax, kYDivs, 0.42, 1);
        const int right = 44;
        const int top = 56;
        const int bottom = 80;
        const cv::Rect plot(left, top, kW - left - right, kH - top - bottom);
        calib::app::chart::drawPlotFrame(chart, plot);
        calib::app::chart::drawMainTitle(chart, "Reprojection error vs field angle", 34, 0.72,
                                         cv::Scalar(28, 28, 30), 1);
        calib::app::chart::drawSubtitle(chart, "Y: reprojection error (px)", left + 2, 54, 0.42,
                                        cv::Scalar(95, 95, 100));

        auto toPoint = [&](double angleDeg, double errPx) {
            const double xN = std::clamp(angleDeg / static_cast<double>(kMaxAngleDeg), 0.0, 1.0);
            const double yN = std::clamp(errPx / yMax, 0.0, 1.0);
            const int x =
                plot.x + static_cast<int>(std::lround(xN * static_cast<double>(plot.width)));
            const int y = plot.y + plot.height -
                          static_cast<int>(std::lround(yN * static_cast<double>(plot.height)));
            return cv::Point(x, y);
        };

        const cv::Scalar gcol = calib::app::chart::gridLineColor();
        const cv::Scalar tcol = calib::app::chart::minorTextColor();
        const int xTickStep = kMaxAngleDeg <= 30 ? 5 : (kMaxAngleDeg <= 75 ? 10 : 15);
        for (int a = 0; a <= kMaxAngleDeg; a += xTickStep) {
            const auto p = toPoint(static_cast<double>(a), 0.0);
            cv::line(chart, cv::Point(p.x, plot.y), cv::Point(p.x, plot.y + plot.height), gcol, 1,
                     cv::LINE_AA);
            std::string lab = std::to_string(a);
            int bl = 0;
            const cv::Size tsz = cv::getTextSize(lab, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl);
            cv::putText(chart, lab, cv::Point(p.x - tsz.width / 2, plot.y + plot.height + 24),
                        cv::FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv::LINE_AA);
        }
        const int yPrec = calib::app::chart::yTickLabelPrecision(yMax);
        for (int yi = 0; yi <= kYDivs; ++yi) {
            const double yv = yMax * static_cast<double>(yi) / static_cast<double>(kYDivs);
            const auto p = toPoint(0.0, yv);
            cv::line(chart, cv::Point(plot.x, p.y), cv::Point(plot.x + plot.width, p.y), gcol, 1,
                     cv::LINE_AA);
            std::ostringstream ylab{};
            ylab << std::fixed << std::setprecision(yPrec) << yv;
            const std::string ys = ylab.str();
            int bl = 0;
            const cv::Size tsz = cv::getTextSize(ys, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl);
            cv::putText(chart, ys, cv::Point(plot.x - 10 - tsz.width, p.y + 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv::LINE_AA);
        }
        calib::app::chart::drawCenteredXAxisCaption(chart, "Field angle (deg)", plot,
                                                    plot.y + plot.height + 48, 0.52, tcol);

        std::vector<cv::Point> meanLine{};
        std::vector<cv::Point> maxLine{};
        for (int b = 0; b < binCount; ++b) {
            const int n = binCounts[static_cast<std::size_t>(b)];
            const double angleDeg = static_cast<double>(b * kAngleBinDeg);
            const double meanErr =
                n > 0 ? (binErrorSum[static_cast<std::size_t>(b)] / static_cast<double>(n)) : 0.0;
            const double maxErr = binErrorMax[static_cast<std::size_t>(b)];
            if (n > 0) {
                meanLine.push_back(toPoint(angleDeg, meanErr));
                maxLine.push_back(toPoint(angleDeg, maxErr));
            }
        }
        if (maxLine.size() >= 2) {
            cv::polylines(chart, maxLine, false, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        }
        if (meanLine.size() >= 2) {
            cv::polylines(chart, meanLine, false, cv::Scalar(0, 180, 0), 3, cv::LINE_AA);
        }
        calib::app::chart::drawLegendRow(chart, plot.x + 8, plot.y + 18, cv::Scalar(0, 180, 0),
                                         "Mean error (px)");
        calib::app::chart::drawLegendRow(chart, plot.x + 200, plot.y + 18, cv::Scalar(0, 0, 255),
                                         "Max error (px)");
        cv::imwrite(vizDir + "/field_angle_error.png", chart);

        // Pixel radius vs field angle:
        // r(theta) = || project(ray(theta, phi)) - (cx,cy) || in pixels.
        // We sample multiple azimuth angles phi to support asymmetric models; report mean only.
        std::ofstream radCsv(vizDir + "/pixel_radius_vs_field_angle.csv", std::ios::binary);
        radCsv << "angle_deg,radius_px\n";
        const double cx = result.parameters.intrinsics.cx;
        const double cy2 = result.parameters.intrinsics.cy;
        constexpr int kAzimuthSamples = 24;
        std::vector<cv::Point> radMeanLine{};
        double radYMax = 0.0;
        auto toRadPoint = [&](double angleDeg, double radiusPx, const cv::Rect &radPlot,
                              double radScaleMax) {
            const double xN = std::clamp(angleDeg / static_cast<double>(kMaxAngleDeg), 0.0, 1.0);
            const double yN = std::clamp(radiusPx / radScaleMax, 0.0, 1.0);
            const int x =
                radPlot.x + static_cast<int>(std::lround(xN * static_cast<double>(radPlot.width)));
            const int y = radPlot.y + radPlot.height -
                          static_cast<int>(std::lround(yN * static_cast<double>(radPlot.height)));
            return cv::Point(x, y);
        };
        for (int deg = 0; deg <= kMaxAngleDeg; ++deg) {
            const double theta = static_cast<double>(deg) * (M_PI / 180.0);
            double sum = 0.0;
            int n = 0;
            for (int i = 0; i < kAzimuthSamples; ++i) {
                const double phi = (2.0 * M_PI) * (static_cast<double>(i) / kAzimuthSamples);
                calib::core::Vec3 ray{.x = std::sin(theta) * std::cos(phi),
                                      .y = std::sin(theta) * std::sin(phi),
                                      .z = std::cos(theta)};
                const auto px = cameraModel->project(ray, result.parameters);
                if (!std::isfinite(px.x) || !std::isfinite(px.y)) {
                    continue;
                }
                const double rpx = std::hypot(px.x - cx, px.y - cy2);
                if (!std::isfinite(rpx)) {
                    continue;
                }
                sum += rpx;
                ++n;
            }
            if (n <= 0) {
                continue;
            }
            const double mean = sum / static_cast<double>(n);
            radCsv << deg << "," << mean << "\n";
            radYMax = std::max(radYMax, mean);
        }

        // Render a PNG chart for pixel radius vs field angle (mean only).
        {
            cv::Mat radChart(kH, kW, CV_8UC3);
            calib::app::chart::fillChartBackground(radChart);
            const double radScaleMax = std::max(1.0, radYMax * 1.05);
            const int radLeft =
                calib::app::chart::measureLeftMarginForYTicks(radScaleMax, kYDivs, 0.42, 1);
            const cv::Rect radPlot(radLeft, top, kW - radLeft - right, kH - top - bottom);
            calib::app::chart::drawPlotFrame(radChart, radPlot);
            calib::app::chart::drawMainTitle(radChart, "Pixel radius vs field angle", 34, 0.72,
                                             cv::Scalar(28, 28, 30), 1);
            calib::app::chart::drawSubtitle(radChart, "Y: pixel radius from principal point (px)",
                                            radLeft + 2, 54, 0.42, cv::Scalar(95, 95, 100));

            const cv::Scalar rgcol = calib::app::chart::gridLineColor();
            const cv::Scalar rtcol = calib::app::chart::minorTextColor();
            for (int a = 0; a <= kMaxAngleDeg; a += xTickStep) {
                const auto p = toRadPoint(static_cast<double>(a), 0.0, radPlot, radScaleMax);
                cv::line(radChart, cv::Point(p.x, radPlot.y),
                         cv::Point(p.x, radPlot.y + radPlot.height), rgcol, 1, cv::LINE_AA);
                std::string lab = std::to_string(a);
                int bl = 0;
                const cv::Size tsz = cv::getTextSize(lab, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl);
                cv::putText(radChart, lab,
                            cv::Point(p.x - tsz.width / 2, radPlot.y + radPlot.height + 24),
                            cv::FONT_HERSHEY_SIMPLEX, 0.44, rtcol, 1, cv::LINE_AA);
            }

            const int radPrec = calib::app::chart::yTickLabelPrecision(radScaleMax);
            for (int yi = 0; yi <= kYDivs; ++yi) {
                const double yv =
                    radScaleMax * static_cast<double>(yi) / static_cast<double>(kYDivs);
                const auto p = toRadPoint(0.0, yv, radPlot, radScaleMax);
                cv::line(radChart, cv::Point(radPlot.x, p.y),
                         cv::Point(radPlot.x + radPlot.width, p.y), rgcol, 1, cv::LINE_AA);
                std::ostringstream ylab{};
                ylab << std::fixed << std::setprecision(radPrec) << yv;
                const std::string ys = ylab.str();
                int bl2 = 0;
                const cv::Size tsz = cv::getTextSize(ys, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl2);
                cv::putText(radChart, ys, cv::Point(radPlot.x - 10 - tsz.width, p.y + 5),
                            cv::FONT_HERSHEY_SIMPLEX, 0.44, rtcol, 1, cv::LINE_AA);
            }
            calib::app::chart::drawCenteredXAxisCaption(radChart, "Field angle (deg)", radPlot,
                                                        radPlot.y + radPlot.height + 48, 0.52,
                                                        rtcol);

            // Re-read the CSV we just wrote in-memory by recomputing quickly for plotting.
            // (We keep this local to avoid storing all stats twice.)
            for (int deg = 0; deg <= kMaxAngleDeg; ++deg) {
                const double theta = static_cast<double>(deg) * (M_PI / 180.0);
                double sum = 0.0;
                int n = 0;
                for (int i = 0; i < kAzimuthSamples; ++i) {
                    const double phi = (2.0 * M_PI) * (static_cast<double>(i) / kAzimuthSamples);
                    calib::core::Vec3 ray{.x = std::sin(theta) * std::cos(phi),
                                          .y = std::sin(theta) * std::sin(phi),
                                          .z = std::cos(theta)};
                    const auto px = cameraModel->project(ray, result.parameters);
                    if (!std::isfinite(px.x) || !std::isfinite(px.y)) {
                        continue;
                    }
                    const double rpx = std::hypot(px.x - cx, px.y - cy2);
                    if (!std::isfinite(rpx)) {
                        continue;
                    }
                    sum += rpx;
                    ++n;
                }
                if (n <= 0) {
                    continue;
                }
                const double mean = sum / static_cast<double>(n);
                radMeanLine.push_back(
                    toRadPoint(static_cast<double>(deg), mean, radPlot, radScaleMax));
            }

            if (radMeanLine.size() >= 2) {
                cv::polylines(radChart, radMeanLine, false, cv::Scalar(37, 99, 235), 3,
                              cv::LINE_AA);
            }
            calib::app::chart::drawLegendRow(radChart, radPlot.x + 8, radPlot.y + 18,
                                             cv::Scalar(37, 99, 235), "Mean radius (px)");
            cv::imwrite(vizDir + "/pixel_radius_vs_field_angle.png", radChart);
        }

        // Angular resolution profile computed from unprojection differential:
        // resolution ~= angle(ray(u,v), ray(u+1,v)) [deg/pixel].
        // Sample multiple horizontal scanlines (v) to support asymmetric behavior; report mean
        // only.
        const std::array<double, 5> sampleV = {
            static_cast<double>(imageH - 1) * 0.15, static_cast<double>(imageH - 1) * 0.35,
            static_cast<double>(imageH - 1) * 0.50, static_cast<double>(imageH - 1) * 0.65,
            static_cast<double>(imageH - 1) * 0.85,
        };
        std::vector<double> resBinSum(static_cast<std::size_t>(binCount), 0.0);
        std::vector<int> resBinCount(static_cast<std::size_t>(binCount), 0);
        double resYMax = 0.0;

        for (double vv : sampleV) {
            for (int u = 0; u < imageW - 1; ++u) {
                const auto r0 = cameraModel->unproject({.x = static_cast<double>(u), .y = vv},
                                                       result.parameters);
                const auto r1 = cameraModel->unproject({.x = static_cast<double>(u + 1), .y = vv},
                                                       result.parameters);
                const double fieldAngleDeg = angleBetweenDeg({.x = 0.0, .y = 0.0, .z = 1.0}, r0);
                const double degPerPixel = angleBetweenDeg(r0, r1);
                if (!std::isfinite(fieldAngleDeg) || !std::isfinite(degPerPixel)) {
                    continue;
                }
                const int bi = std::clamp(
                    static_cast<int>(std::lround(fieldAngleDeg / kAngleBinDeg)), 0, binCount - 1);
                resBinSum[static_cast<std::size_t>(bi)] += degPerPixel;
                resBinCount[static_cast<std::size_t>(bi)] += 1;
                resYMax = std::max(resYMax, degPerPixel);
            }
        }

        std::ofstream resCsv(vizDir + "/angular_resolution_vs_field_angle.csv", std::ios::binary);
        resCsv << "angle_deg,resolution_deg_per_px\n";
        for (int b = 0; b < binCount; ++b) {
            const int n = resBinCount[static_cast<std::size_t>(b)];
            const double meanRes =
                n > 0 ? (resBinSum[static_cast<std::size_t>(b)] / static_cast<double>(n)) : 0.0;
            const int angleDeg = b * kAngleBinDeg;
            resCsv << angleDeg << "," << meanRes << "\n";
        }

        cv::Mat resChart(kH, kW, CV_8UC3);
        calib::app::chart::fillChartBackground(resChart);
        const double resScaleMax = std::max(0.001, resYMax * 1.15);
        const int resLeft =
            calib::app::chart::measureLeftMarginForYTicks(resScaleMax, kYDivs, 0.42, 1);
        const cv::Rect resPlot(resLeft, top, kW - resLeft - right, kH - top - bottom);
        calib::app::chart::drawPlotFrame(resChart, resPlot);
        calib::app::chart::drawMainTitle(resChart, "Angular resolution vs field angle", 34, 0.72,
                                         cv::Scalar(28, 28, 30), 1);
        calib::app::chart::drawSubtitle(resChart,
                                        "Y: angular resolution on horizontal meridian (deg/px)",
                                        resLeft + 2, 54, 0.42, cv::Scalar(95, 95, 100));

        auto toResPoint = [&](double angleDeg, double resDegPerPx) {
            const double xN = std::clamp(angleDeg / static_cast<double>(kMaxAngleDeg), 0.0, 1.0);
            const double yN = std::clamp(resDegPerPx / resScaleMax, 0.0, 1.0);
            const int x =
                resPlot.x + static_cast<int>(std::lround(xN * static_cast<double>(resPlot.width)));
            const int y = resPlot.y + resPlot.height -
                          static_cast<int>(std::lround(yN * static_cast<double>(resPlot.height)));
            return cv::Point(x, y);
        };
        const cv::Scalar rgcol = calib::app::chart::gridLineColor();
        const cv::Scalar rtcol = calib::app::chart::minorTextColor();
        for (int a = 0; a <= kMaxAngleDeg; a += xTickStep) {
            const auto p = toResPoint(static_cast<double>(a), 0.0);
            cv::line(resChart, cv::Point(p.x, resPlot.y),
                     cv::Point(p.x, resPlot.y + resPlot.height), rgcol, 1, cv::LINE_AA);
            std::string lab = std::to_string(a);
            int bl = 0;
            const cv::Size tsz = cv::getTextSize(lab, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl);
            cv::putText(resChart, lab,
                        cv::Point(p.x - tsz.width / 2, resPlot.y + resPlot.height + 24),
                        cv::FONT_HERSHEY_SIMPLEX, 0.44, rtcol, 1, cv::LINE_AA);
        }
        const int resPrec = calib::app::chart::yTickLabelPrecision(resScaleMax);
        for (int yi = 0; yi <= kYDivs; ++yi) {
            const double yv = resScaleMax * static_cast<double>(yi) / static_cast<double>(kYDivs);
            const auto p = toResPoint(0.0, yv);
            cv::line(resChart, cv::Point(resPlot.x, p.y), cv::Point(resPlot.x + resPlot.width, p.y),
                     rgcol, 1, cv::LINE_AA);
            std::ostringstream ylab{};
            ylab << std::fixed << std::setprecision(resPrec) << yv;
            const std::string ys = ylab.str();
            int bl2 = 0;
            const cv::Size tsz = cv::getTextSize(ys, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl2);
            cv::putText(resChart, ys, cv::Point(resPlot.x - 10 - tsz.width, p.y + 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.44, rtcol, 1, cv::LINE_AA);
        }
        calib::app::chart::drawCenteredXAxisCaption(resChart, "Field angle (deg)", resPlot,
                                                    resPlot.y + resPlot.height + 48, 0.52, rtcol);

        std::vector<cv::Point> resMeanLine{};
        for (int b = 0; b < binCount; ++b) {
            const int n = resBinCount[static_cast<std::size_t>(b)];
            if (n <= 0) {
                continue;
            }
            const double angleDeg = static_cast<double>(b * kAngleBinDeg);
            const double meanRes = resBinSum[static_cast<std::size_t>(b)] / static_cast<double>(n);
            resMeanLine.push_back(toResPoint(angleDeg, meanRes));
        }
        if (resMeanLine.size() >= 2) {
            cv::polylines(resChart, resMeanLine, false, cv::Scalar(200, 120, 0), 3, cv::LINE_AA);
        }
        calib::app::chart::drawLegendRow(resChart, resPlot.x + 8, resPlot.y + 18,
                                         cv::Scalar(200, 120, 0), "Mean resolution (deg/px)");
        cv::imwrite(vizDir + "/angular_resolution_vs_field_angle.png", resChart);
    }

    report << "target_id: " << targetId << "\n";
    report << "grid_rows_cols: " << gridRows << " " << gridCols << "\n";
    report << "frames_total: " << frames.size() << "\n";
    report << "frames_with_detections: " << validFrames << "\n";
    report << "expected_points_per_frame: " << expectedPerFrame << "\n";
    report << "detection_quality_valid: " << (quality.valid ? "true" : "false") << "\n";
    report << "detection_quality_score: " << quality.score << "\n";
    report << "detection_quality_reason: " << quality.reason << "\n";
    report << "solver_converged: " << (result.converged ? "true" : "false") << "\n";
    report << "rms_reprojection_error: " << result.quality.rmsReprojectionError << "\n";
    report << "max_reprojection_error: " << result.quality.maxReprojectionError << "\n";
    report << "solver_summary: " << result.solverSummary << "\n";
    if (hasFoV) {
        report << "fov_left_deg: " << fov.leftDeg << "\n";
        report << "fov_right_deg: " << fov.rightDeg << "\n";
        report << "fov_top_deg: " << fov.topDeg << "\n";
        report << "fov_bottom_deg: " << fov.bottomDeg << "\n";
        report << "fov_horizontal_deg: " << fov.horizontalDeg << "\n";
        report << "fov_vertical_deg: " << fov.verticalDeg << "\n";
    }
}

} // namespace calib::app::viz
