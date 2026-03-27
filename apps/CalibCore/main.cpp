/**
 * @file main.cpp
 * @brief `CalibCore`: load images (folder or DoE single file), detect targets,
 *        run Ceres (single or compare-all), export JSON; write EEPROM when converged; extended
 * report; with @c --debug also viz, summaries, compare-all JSON, profile.
 *
 * Configuration is read from OpenCV YAML/JSON (@c --config); @c --image supplies the input path.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <opencv2/calib3d.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/persistence.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "AppShared.hpp"
#include "CalibrationVisualization.hpp"
#include "FieldAngleChart.hpp"

#include "calib/core/CalibrationRunConfig.hpp"
#include "calib/core/DetectionPipeline.hpp"
#include "calib/core/Logging.hpp"
#include "calib/core/ModuleFactory.hpp"
#include "calib/core/ReprojectionMetrics.hpp"
#include "calib/eeprom/Crc32.hpp"

#ifndef CALIBCORE_VERSION_STRING
#define CALIBCORE_VERSION_STRING "0.1.0"
#endif

namespace {

using RunConfig = calib::core::CalibrationRunConfig;

/** Fixed artifact paths under @c outputs/ (extras written only with @c --debug). */
namespace default_output_paths {
inline constexpr const char kJson[] = "outputs/calibration_result.json";
inline constexpr const char kEeprom[] = "outputs/calibration_eeprom.bin";
inline constexpr const char kComparisonJson[] = "outputs/calibration_model_comparison.json";
inline constexpr const char kVizDir[] = "outputs/viz";
inline constexpr const char kProfileJson[] = "outputs/runtime_profile.json";
} // namespace default_output_paths

/** Compare-all may label a run as @c radial_poly_cam_7 (or @c radial_poly_cam[7] legacy); use the
 * base id for factory lookup. */
std::string baseCameraModelIdFromCompareAllLabel(const std::string &label) {
    const auto pos = label.find('[');
    if (pos == std::string::npos) {
        // New variant scheme: <base>_<N> where <N> is trailing digits.
        const auto lastUnd = label.rfind('_');
        if (lastUnd != std::string::npos && lastUnd + 1 < label.size()) {
            bool allDigits = true;
            for (std::size_t i = lastUnd + 1; i < label.size(); ++i) {
                if (label[i] < '0' || label[i] > '9') {
                    allDigits = false;
                    break;
                }
            }
            if (allDigits) {
                return label.substr(0, lastUnd);
            }
        }
        return label;
    }
    return label.substr(0, pos);
}

/** Per-point MAE (px) for ranking camera-model analysis; parallel to @p ranked model order. */
std::vector<double> computeMeanAbsPxForCompareAllRows(
    const calib::core::ObservationSet &detectionSet,
    const std::vector<std::pair<std::string, calib::core::CalibrationResult>> &ranked) {
    std::vector<double> out;
    out.reserve(ranked.size());
    for (const auto &[label, res] : ranked) {
        auto model = calib::core::createCameraModel(baseCameraModelIdFromCompareAllLabel(label));
        calib::core::ProjectionModelAdapter pm{};
        pm.modelId = model->id();
        pm.project = [model](const calib::core::Vec3 &p, const calib::core::ParameterBlock &pb) {
            return model->project(p, pb);
        };
        const auto dist = calib::core::computeReprojectionErrorDistribution(
            detectionSet, res, pm, detectionSet.targetType);
        out.push_back(dist.valid ? dist.meanAbsPx : std::numeric_limits<double>::infinity());
    }
    return out;
}

void reorderCompareAllByMeanAbs(
    std::vector<std::pair<std::string, calib::core::CalibrationResult>> &ranked,
    std::vector<double> &meanAbsPx) {
    if (ranked.size() != meanAbsPx.size() || ranked.empty()) {
        return;
    }
    std::vector<std::size_t> order(ranked.size());
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const auto &ra = ranked[a].second;
        const auto &rb = ranked[b].second;
        if (ra.converged != rb.converged) {
            return ra.converged && !rb.converged;
        }
        return meanAbsPx[a] < meanAbsPx[b];
    });
    std::vector<std::pair<std::string, calib::core::CalibrationResult>> newRanked;
    std::vector<double> newMae;
    newRanked.reserve(ranked.size());
    newMae.reserve(meanAbsPx.size());
    for (std::size_t idx : order) {
        newRanked.emplace_back(std::move(ranked[idx].first), std::move(ranked[idx].second));
        newMae.push_back(meanAbsPx[idx]);
    }
    ranked = std::move(newRanked);
    meanAbsPx = std::move(newMae);
}

/** Prints full usage; module IDs are listed in `CalibCore --dump-default-config`. */
void printUsage() {
    std::cout
        << "Usage:\n"
        << "  CalibCore --config <path> --image <path>\n\n"
        << "  --config <path>   Run configuration (YAML/JSON): modules, solver, pipeline, "
           "geometry, "
           "Ceres options, mode (single | compare-all | validate-intrinsics), etc.\n"
        << "  --image <path>    Input folder of images or a single image file. Set "
           "paths.image_input in "
           "the\n"
        << "                    config to \"directory\" or \"file\", or omit for auto (doe → file; "
           "other targets → directory).\n\n"
        << "  --dump-default-config   Print full default YAML (all options) to stdout and exit.\n"
        << "  --help, -h              Show this help.\n";
}

struct ParsedRun {
    RunConfig config{};
    std::string singleImagePath{};
};

/** Resolves @c paths.image_input: empty → auto from target id. */
std::string resolveImageInputKind(const RunConfig &cfg) {
    if (!cfg.imageInputKind.empty()) {
        return cfg.imageInputKind;
    }
    return (cfg.targetId == "doe") ? "file" : "directory";
}

/**
 * Overlays `target_geometry.planar` and `target_geometry.doe` from the run file onto detector
 * options so the run config wins over optional `paths.target_config`.
 */
void applyRunGeometryOntoTargetOptions(const RunConfig &run,
                                       calib::core::TargetFactoryOptions &targetOptions) {
    targetOptions.rows = run.planar.rows;
    targetOptions.cols = run.planar.cols;
    targetOptions.squareSizeMeters = run.planar.squareSizeMeters;
    targetOptions.markerSizeMeters = run.planar.squareSizeMeters * 0.7F;
    targetOptions.tagSizeMeters = run.planar.squareSizeMeters;
    targetOptions.tagSpacingMeters = run.planar.squareSizeMeters * 0.25F;
    targetOptions.doEWavelengthUm = run.doe.wavelengthUm;
    targetOptions.doEPeriodXUm = run.doe.periodXUm;
    targetOptions.doEPeriodYUm = run.doe.periodYUm;
}

/** Parses @c --config and @c --image only; all other run parameters come from the config file. */
std::optional<ParsedRun> parseArgs(int argc, char **argv) {
    std::string configPath{};
    std::string imagePath{};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--config") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --config\n";
                printUsage();
                return std::nullopt;
            }
            configPath = argv[++i];
            continue;
        }
        if (arg == "--image") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --image\n";
                printUsage();
                return std::nullopt;
            }
            imagePath = argv[++i];
            continue;
        }
        std::cerr << "Unknown argument: " << arg << "\n";
        printUsage();
        return std::nullopt;
    }

    if (configPath.empty()) {
        std::cerr << "Required: --config <path>\n";
        printUsage();
        return std::nullopt;
    }
    if (imagePath.empty()) {
        std::cerr << "Required: --image <path>\n";
        printUsage();
        return std::nullopt;
    }

    RunConfig options = calib::core::makeDefaultCalibrationRunConfig();
    std::string loadErr{};
    if (!calib::core::loadCalibrationRunConfigFromFile(configPath, options, &loadErr)) {
        std::cerr << "Failed to load run config: " << configPath << "\n";
        if (!loadErr.empty()) {
            std::cerr << "Details: " << loadErr << "\n";
        }
        return std::nullopt;
    }

    const std::string kind = resolveImageInputKind(options);
    if (kind != "directory" && kind != "file") {
        std::cerr << "paths.image_input must be 'directory', 'file', or empty (auto)\n";
        printUsage();
        return std::nullopt;
    }
    if (options.targetId == "doe" && kind != "file") {
        std::cerr << "DoE target requires paths.image_input: file (or omit for auto)\n";
        printUsage();
        return std::nullopt;
    }

    std::string singleImagePath{};
    const std::filesystem::path ip(imagePath);
    if (kind == "directory") {
        if (!std::filesystem::is_directory(ip)) {
            std::cerr
                << "--image must be an existing directory when paths.image_input is directory\n";
            printUsage();
            return std::nullopt;
        }
        options.imagesDir = imagePath;
    } else {
        if (!std::filesystem::is_regular_file(ip)) {
            std::cerr << "--image must be an existing file when paths.image_input is file\n";
            printUsage();
            return std::nullopt;
        }
        singleImagePath = imagePath;
        options.imagesDir.clear();
    }

    if (!calib::app::validateCalibrationRunConfig(options, std::cerr)) {
        printUsage();
        return std::nullopt;
    }
    if (options.mode == "compare-all" && !options.cameraModelId.empty() &&
        options.cameraModelId != "pinhole_radtan_dual") {
        std::cerr << "Warning: modules.camera_model is ignored when mode is compare-all.\n";
    }
    if (options.mode == "validate-intrinsics") {
        options.solver.fixIntrinsicsAndDistortion = true;
    }
    ParsedRun out{};
    out.config = std::move(options);
    out.singleImagePath = std::move(singleImagePath);
    return out;
}

/** JSON array of per-model results for @c --mode compare-all (ranked by MAE when @p meanAbsPx is
 * set). */
std::string toComparisonJson(
    const std::vector<std::pair<std::string, calib::core::CalibrationResult>> &rankedResults,
    const std::vector<double> *meanAbsPxPerModel,
    const std::unordered_map<std::string, double> *perModelSolveMs) {
    auto escapeJson = [](const std::string &s) {
        std::string out{};
        out.reserve(s.size());
        for (char c : s) {
            switch (c) {
            case '\"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                out += c;
                break;
            }
        }
        return out;
    };

    auto summarizeParameters = [](const calib::core::ParameterBlock &pb) {
        std::ostringstream ps{};
        ps << std::fixed << std::setprecision(3);
        ps << "fx=" << pb.intrinsics.fx << " fy=" << pb.intrinsics.fy << " cx=" << pb.intrinsics.cx
           << " cy=" << pb.intrinsics.cy;
        if (std::abs(pb.intrinsics.skew) > 1e-12) {
            ps << " skew=" << pb.intrinsics.skew;
        }
        const auto &k = pb.forwardDistortion.coefficients;
        if (!k.empty()) {
            ps << " k=[";
            constexpr std::size_t kMaxShow = 4;
            const std::size_t n = std::min(k.size(), kMaxShow);
            for (std::size_t i = 0; i < n; ++i) {
                if (i > 0) {
                    ps << ", ";
                }
                ps << k[i];
            }
            if (k.size() > kMaxShow) {
                ps << ", ...";
            }
            ps << "]";
        }
        return ps.str();
    };

    std::ostringstream os{};
    os << std::fixed << std::setprecision(8);
    os << "{\n  \"models\": [\n";
    for (std::size_t i = 0; i < rankedResults.size(); ++i) {
        const auto &[modelId, result] = rankedResults[i];
        os << "    {\n";
        os << "      \"modelId\": \"" << escapeJson(modelId) << "\",\n";
        os << "      \"converged\": " << (result.converged ? "true" : "false") << ",\n";
        if (meanAbsPxPerModel != nullptr && i < meanAbsPxPerModel->size()) {
            const double mae = (*meanAbsPxPerModel)[i];
            if (std::isfinite(mae)) {
                os << "      \"meanAbsReprojectionErrorPx\": " << mae << ",\n";
            } else {
                os << "      \"meanAbsReprojectionErrorPx\": null,\n";
            }
        }
        os << "      \"parameterSummary\": \"" << escapeJson(summarizeParameters(result.parameters))
           << "\",\n";
        if (perModelSolveMs != nullptr) {
            const auto it = perModelSolveMs->find(modelId);
            if (it != perModelSolveMs->end()) {
                os << "      \"solveTimeMs\": " << it->second << ",\n";
            } else {
                os << "      \"solveTimeMs\": null,\n";
            }
        }
        os << "      \"rmsReprojectionError\": " << result.quality.rmsReprojectionError << ",\n";
        os << "      \"maxReprojectionError\": " << result.quality.maxReprojectionError << ",\n";
        os << "      \"solverSummary\": \"" << escapeJson(result.solverSummary) << "\"\n";
        os << "    }";
        if (i + 1 < rankedResults.size()) {
            os << ",";
        }
        os << "\n";
    }
    os << "  ]\n}\n";
    return os.str();
}

/** Multi-model distortion-radius and angular-resolution vs field-angle charts (compare-all only).
 */
void writeCompareAllDistortionVisualization(
    const std::string &vizDir,
    const std::vector<std::pair<std::string, calib::core::CalibrationResult>> &rankedResults,
    const std::vector<calib::core::FrameObservations> &detections) {
    if (rankedResults.empty()) {
        return;
    }
    std::filesystem::create_directories(vizDir);

    constexpr int kMaxAngleDeg = 120;
    constexpr int kAngleStepDeg = 1;
    std::ofstream csv(vizDir + "/compare_all_radius_vs_field_angle.csv", std::ios::binary);
    csv << "model_id,angle_deg,radius_px\n";

    struct Curve {
        std::string modelId{};
        std::vector<cv::Point2d> points{};
        std::vector<cv::Point2d> resolutionPoints{};
        std::vector<cv::Point2d> fieldAngleErrMeanPoints{};
        std::vector<cv::Point2d> fieldAngleErrMaxPoints{};
        int maxSampleAngleDeg{0};
    };
    std::vector<Curve> curves{};
    curves.reserve(rankedResults.size());
    double globalMaxRadius = 0.0;
    double globalMaxFieldAngleErrorPx = 0.0;
    double globalMaxFieldAngleDeg = 10.0;
    auto localAngleBetweenDeg = [](const calib::core::Vec3 &a, const calib::core::Vec3 &b) {
        const double an = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
        const double bn = std::sqrt(b.x * b.x + b.y * b.y + b.z * b.z);
        if (an <= 1e-12 || bn <= 1e-12) {
            return 0.0;
        }
        const double dot = (a.x * b.x + a.y * b.y + a.z * b.z) / (an * bn);
        return std::acos(std::clamp(dot, -1.0, 1.0)) * (180.0 / M_PI);
    };

    for (const auto &[modelId, result] : rankedResults) {
        auto model = calib::core::createCameraModel(baseCameraModelIdFromCompareAllLabel(modelId));
        Curve curve{};
        curve.modelId = modelId;
        std::unordered_map<std::string, calib::core::FrameDiagnostics> diagByFrame{};
        for (const auto &fd : result.frameDiagnostics) {
            diagByFrame[fd.frameId] = fd;
        }
        double modelMaxObservedAngleDeg = 0.0;
        for (const auto &obs : detections) {
            const auto it = diagByFrame.find(obs.frameId);
            if (it == diagByFrame.end()) {
                continue;
            }
            const auto &fd = it->second;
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
                const double x = pCam.at<double>(0, 0);
                const double y = pCam.at<double>(1, 0);
                const double z = pCam.at<double>(2, 0);
                if (z <= 0.0) {
                    continue;
                }
                const double thetaDeg = std::atan2(std::sqrt(x * x + y * y), z) * (180.0 / M_PI);
                modelMaxObservedAngleDeg = std::max(modelMaxObservedAngleDeg, thetaDeg);
            }
        }
        if (modelMaxObservedAngleDeg < 1.0) {
            modelMaxObservedAngleDeg = 45.0;
        }
        const int modelMaxSampleAngleDeg =
            std::max(5, static_cast<int>(std::ceil((modelMaxObservedAngleDeg + 2.0) / 5.0) * 5.0));
        curve.maxSampleAngleDeg = modelMaxSampleAngleDeg;
        globalMaxFieldAngleDeg =
            std::max(globalMaxFieldAngleDeg, static_cast<double>(modelMaxSampleAngleDeg));

        // Field-angle reprojection error curve (binned by viewing angle).
        // This mirrors the single-model visualisation in CalibrationVisualization.cpp.
        constexpr int kAngleBinDeg = 5;
        const int binCount = (modelMaxSampleAngleDeg / kAngleBinDeg) + 1;
        std::vector<double> binErrorSum(static_cast<std::size_t>(binCount), 0.0);
        std::vector<double> binErrorMax(static_cast<std::size_t>(binCount), 0.0);
        std::vector<int> binCounts(static_cast<std::size_t>(binCount), 0);
        for (const auto &obs : detections) {
            const auto it = diagByFrame.find(obs.frameId);
            if (it == diagByFrame.end()) {
                continue;
            }
            const auto &fd = it->second;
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
                const auto px = model->project(pointInCamera, result.parameters);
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
            }
        }
        for (int b = 0; b < binCount; ++b) {
            const int n = binCounts[static_cast<std::size_t>(b)];
            if (n <= 0) {
                continue;
            }
            const double meanErr =
                binErrorSum[static_cast<std::size_t>(b)] / static_cast<double>(n);
            const double maxErr = binErrorMax[static_cast<std::size_t>(b)];
            const double angleDeg = static_cast<double>(b * kAngleBinDeg);
            curve.fieldAngleErrMeanPoints.emplace_back(angleDeg, meanErr);
            curve.fieldAngleErrMaxPoints.emplace_back(angleDeg, maxErr);
            globalMaxFieldAngleErrorPx =
                std::max(globalMaxFieldAngleErrorPx, std::max(meanErr, maxErr));
        }

        for (int deg = 0; deg <= std::min(kMaxAngleDeg, modelMaxSampleAngleDeg);
             deg += kAngleStepDeg) {
            const double theta = static_cast<double>(deg) * (M_PI / 180.0);
            calib::core::Vec3 ray{.x = std::sin(theta), .y = 0.0, .z = std::cos(theta)};
            const auto px = model->project(ray, result.parameters);
            if (!std::isfinite(px.x) || !std::isfinite(px.y)) {
                continue;
            }
            const double cx = result.parameters.intrinsics.cx;
            const double cy = result.parameters.intrinsics.cy;
            const double radiusPx =
                std::sqrt((px.x - cx) * (px.x - cx) + (px.y - cy) * (px.y - cy));
            if (!std::isfinite(radiusPx)) {
                continue;
            }
            curve.points.emplace_back(static_cast<double>(deg), radiusPx);
            csv << modelId << "," << deg << "," << radiusPx << "\n";
            globalMaxRadius = std::max(globalMaxRadius, radiusPx);
        }

        int imageW = 0;
        int imageH = 0;
        for (const auto &obs : detections) {
            if (obs.imageWidth > 1 && obs.imageHeight > 1) {
                imageW = obs.imageWidth;
                imageH = obs.imageHeight;
                break;
            }
        }
        if (imageW > 2 && imageH > 2) {
            const double cy = static_cast<double>(imageH - 1) * 0.5;
            for (int u = 0; u < imageW - 1; ++u) {
                const auto r0 =
                    model->unproject({.x = static_cast<double>(u), .y = cy}, result.parameters);
                const auto r1 =
                    model->unproject({.x = static_cast<double>(u + 1), .y = cy}, result.parameters);
                const double fieldAngleDeg =
                    localAngleBetweenDeg({.x = 0.0, .y = 0.0, .z = 1.0}, r0);
                if (!std::isfinite(fieldAngleDeg) ||
                    fieldAngleDeg > static_cast<double>(modelMaxSampleAngleDeg)) {
                    continue;
                }
                const double degPerPixel = localAngleBetweenDeg(r0, r1);
                if (!std::isfinite(degPerPixel)) {
                    continue;
                }
                curve.resolutionPoints.emplace_back(fieldAngleDeg, degPerPixel);
            }
        }
        curves.push_back(std::move(curve));
    }

    constexpr int kW = 1400;
    constexpr int kH = 900;
    constexpr int kYDivs = 6;
    constexpr int kLegendReserveRight = 320;
    const int top = 56;
    const int bottom = 86;
    cv::Mat chart(kH, kW, CV_8UC3);
    calib::app::chart::fillChartBackground(chart);
    const double yMax = std::max(1.0, globalMaxRadius * 1.05);
    const int left = calib::app::chart::measureLeftMarginForYTicks(yMax, kYDivs, 0.42, 1);
    const int right = kLegendReserveRight;
    const cv::Rect plot(left, top, kW - left - right, kH - top - bottom);
    calib::app::chart::drawPlotFrame(chart, plot);
    calib::app::chart::drawMainTitle(chart, "Camera model analysis: image radius vs field angle",
                                     34, 0.68, cv::Scalar(28, 28, 30), 1);
    calib::app::chart::drawSubtitle(chart, "Y: radial distance from principal point (px)", left + 2,
                                    54, 0.42, cv::Scalar(95, 95, 100));

    const int axisMaxAngleDeg =
        std::max(10, static_cast<int>(std::ceil(globalMaxFieldAngleDeg / 5.0) * 5.0));
    auto toPoint = [&](double angleDeg, double radiusPx) {
        const double xN = std::clamp(angleDeg / static_cast<double>(axisMaxAngleDeg), 0.0, 1.0);
        const double yN = std::clamp(radiusPx / yMax, 0.0, 1.0);
        const int x = plot.x + static_cast<int>(std::lround(xN * static_cast<double>(plot.width)));
        const int y = plot.y + plot.height -
                      static_cast<int>(std::lround(yN * static_cast<double>(plot.height)));
        return cv::Point(x, y);
    };

    const cv::Scalar gcol = calib::app::chart::gridLineColor();
    const cv::Scalar tcol = calib::app::chart::minorTextColor();
    const int xTickStep = axisMaxAngleDeg <= 30 ? 5 : 10;
    for (int a = 0; a <= axisMaxAngleDeg; a += xTickStep) {
        const auto p = toPoint(static_cast<double>(a), 0.0);
        cv::line(chart, cv::Point(p.x, plot.y), cv::Point(p.x, plot.y + plot.height), gcol, 1,
                 cv::LINE_AA);
        std::string lab = std::to_string(a);
        int bl = 0;
        const cv::Size tsz = cv::getTextSize(lab, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl);
        cv::putText(chart, lab, cv::Point(p.x - tsz.width / 2, plot.y + plot.height + 24),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv::LINE_AA);
    }
    const int radPrec = calib::app::chart::yTickLabelPrecision(yMax);
    for (int yi = 0; yi <= kYDivs; ++yi) {
        const double yv = yMax * static_cast<double>(yi) / static_cast<double>(kYDivs);
        const auto p = toPoint(0.0, yv);
        cv::line(chart, cv::Point(plot.x, p.y), cv::Point(plot.x + plot.width, p.y), gcol, 1,
                 cv::LINE_AA);
        std::ostringstream ylab{};
        ylab << std::fixed << std::setprecision(radPrec) << yv;
        const std::string ys = ylab.str();
        int bl2 = 0;
        const cv::Size tsz = cv::getTextSize(ys, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl2);
        cv::putText(chart, ys, cv::Point(plot.x - 10 - tsz.width, p.y + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv::LINE_AA);
    }
    calib::app::chart::drawCenteredXAxisCaption(chart, "Field angle (deg)", plot,
                                                plot.y + plot.height + 48, 0.52, tcol);

    const std::vector<cv::Scalar> palette{
        {31, 119, 180}, {255, 127, 14},  {44, 160, 44},   {214, 39, 40},  {148, 103, 189},
        {140, 86, 75},  {227, 119, 194}, {127, 127, 127}, {188, 189, 34}, {23, 190, 207},
        {0, 0, 180},    {0, 140, 255},   {0, 170, 0},     {180, 0, 0}};

    int legendY = plot.y + 22;
    const int legendX0 = plot.x + plot.width + 14;
    for (std::size_t i = 0; i < curves.size(); ++i) {
        const auto color = palette[i % palette.size()];
        std::vector<cv::Point> line{};
        line.reserve(curves[i].points.size());
        for (const auto &p : curves[i].points) {
            line.push_back(toPoint(p.x, p.y));
        }
        if (line.size() >= 2) {
            cv::polylines(chart, line, false, color, 2, cv::LINE_AA);
        }
        cv::line(chart, cv::Point(legendX0, legendY), cv::Point(legendX0 + 36, legendY), color, 3,
                 cv::LINE_AA);
        cv::putText(chart, curves[i].modelId, cv::Point(legendX0 + 44, legendY + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, cv::Scalar(34, 34, 38), 1, cv::LINE_AA);
        legendY += 22;
    }

    cv::imwrite(vizDir + "/compare_all_radius_vs_field_angle.png", chart);

    // Compare-all field angle error curves (mean + max per model).
    std::ofstream angleCsv(vizDir + "/compare_all_field_angle_error.csv", std::ios::binary);
    angleCsv << "model_id,angle_deg,error_mean_px,error_max_px,samples\n";
    // Recompute and emit samples per model/bin deterministically from the stored points by
    // doing a quick lookup (same binning as above).
    // NOTE: We don't store samples in Curve, so emit samples=0 when unknown.
    for (const auto &c : curves) {
        const std::size_t n =
            std::min(c.fieldAngleErrMeanPoints.size(), c.fieldAngleErrMaxPoints.size());
        for (std::size_t i = 0; i < n; ++i) {
            angleCsv << c.modelId << "," << c.fieldAngleErrMeanPoints[i].x << ","
                     << c.fieldAngleErrMeanPoints[i].y << "," << c.fieldAngleErrMaxPoints[i].y
                     << ",0\n";
        }
    }

    cv::Mat errChart(kH, kW, CV_8UC3);
    calib::app::chart::fillChartBackground(errChart);
    const double errYMax = std::max(1.0, globalMaxFieldAngleErrorPx * 1.05);
    const int errLeft = calib::app::chart::measureLeftMarginForYTicks(errYMax, kYDivs, 0.42, 1);
    const cv::Rect errPlot(errLeft, top, kW - errLeft - right, kH - top - bottom);
    calib::app::chart::drawPlotFrame(errChart, errPlot);
    calib::app::chart::drawMainTitle(errChart,
                                     "Camera model analysis: reprojection error vs field angle", 34,
                                     0.68, cv::Scalar(28, 28, 30), 1);
    calib::app::chart::drawSubtitle(errChart, "Y: reprojection error (px)", errLeft + 2, 54, 0.42,
                                    cv::Scalar(95, 95, 100));

    auto toErrPoint = [&](double angleDeg, double errPx) {
        const double xN = std::clamp(angleDeg / static_cast<double>(axisMaxAngleDeg), 0.0, 1.0);
        const double yN = std::clamp(errPx / errYMax, 0.0, 1.0);
        const int x =
            errPlot.x + static_cast<int>(std::lround(xN * static_cast<double>(errPlot.width)));
        const int y = errPlot.y + errPlot.height -
                      static_cast<int>(std::lround(yN * static_cast<double>(errPlot.height)));
        return cv::Point(x, y);
    };
    for (int a = 0; a <= axisMaxAngleDeg; a += xTickStep) {
        const auto p = toErrPoint(static_cast<double>(a), 0.0);
        cv::line(errChart, cv::Point(p.x, errPlot.y), cv::Point(p.x, errPlot.y + errPlot.height),
                 gcol, 1, cv::LINE_AA);
        std::string lab = std::to_string(a);
        int bl = 0;
        const cv::Size tsz = cv::getTextSize(lab, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl);
        cv::putText(errChart, lab, cv::Point(p.x - tsz.width / 2, errPlot.y + errPlot.height + 24),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv::LINE_AA);
    }
    const int errPrec = calib::app::chart::yTickLabelPrecision(errYMax);
    for (int yi = 0; yi <= kYDivs; ++yi) {
        const double yv = errYMax * static_cast<double>(yi) / static_cast<double>(kYDivs);
        const auto p = toErrPoint(0.0, yv);
        cv::line(errChart, cv::Point(errPlot.x, p.y), cv::Point(errPlot.x + errPlot.width, p.y),
                 gcol, 1, cv::LINE_AA);
        std::ostringstream ylab{};
        ylab << std::fixed << std::setprecision(errPrec) << yv;
        const std::string ys = ylab.str();
        int bl2 = 0;
        const cv::Size tsz = cv::getTextSize(ys, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl2);
        cv::putText(errChart, ys, cv::Point(errPlot.x - 10 - tsz.width, p.y + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv::LINE_AA);
    }
    calib::app::chart::drawCenteredXAxisCaption(errChart, "Field angle (deg)", errPlot,
                                                errPlot.y + errPlot.height + 48, 0.52, tcol);
    int errLegendY = errPlot.y + 22;
    const int errLegendX0 = errPlot.x + errPlot.width + 14;
    for (std::size_t i = 0; i < curves.size(); ++i) {
        const auto color = palette[i % palette.size()];
        std::vector<cv::Point> line{};
        line.reserve(curves[i].fieldAngleErrMeanPoints.size());
        for (const auto &p : curves[i].fieldAngleErrMeanPoints) {
            line.push_back(toErrPoint(p.x, p.y));
        }
        if (line.size() >= 2) {
            cv::polylines(errChart, line, false, color, 2, cv::LINE_AA);
        }
        cv::line(errChart, cv::Point(errLegendX0, errLegendY),
                 cv::Point(errLegendX0 + 36, errLegendY), color, 3, cv::LINE_AA);
        cv::putText(errChart, curves[i].modelId, cv::Point(errLegendX0 + 44, errLegendY + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, cv::Scalar(34, 34, 38), 1, cv::LINE_AA);
        errLegendY += 22;
    }
    cv::imwrite(vizDir + "/compare_all_field_angle_error.png", errChart);

    std::ofstream resCsv(vizDir + "/compare_all_angular_resolution_vs_field_angle.csv",
                         std::ios::binary);
    resCsv << "model_id,angle_deg,resolution_deg_per_px\n";
    double globalMaxResolution = 0.0;
    for (const auto &c : curves) {
        for (const auto &p : c.resolutionPoints) {
            resCsv << c.modelId << "," << p.x << "," << p.y << "\n";
            globalMaxResolution = std::max(globalMaxResolution, p.y);
        }
    }

    cv::Mat resChart(kH, kW, CV_8UC3);
    calib::app::chart::fillChartBackground(resChart);
    const double resYMax = std::max(0.001, globalMaxResolution * 1.05);
    const int resLeft = calib::app::chart::measureLeftMarginForYTicks(resYMax, kYDivs, 0.42, 1);
    const cv::Rect resPlot(resLeft, top, kW - resLeft - right, kH - top - bottom);
    calib::app::chart::drawPlotFrame(resChart, resPlot);
    calib::app::chart::drawMainTitle(resChart,
                                     "Camera model analysis: angular resolution vs field angle", 34,
                                     0.68, cv::Scalar(28, 28, 30), 1);
    calib::app::chart::drawSubtitle(resChart,
                                    "Y: angular resolution on horizontal meridian (deg/px)",
                                    resLeft + 2, 54, 0.42, cv::Scalar(95, 95, 100));

    auto toResPoint = [&](double angleDeg, double degPerPx) {
        const double xN = std::clamp(angleDeg / static_cast<double>(axisMaxAngleDeg), 0.0, 1.0);
        const double yN = std::clamp(degPerPx / resYMax, 0.0, 1.0);
        const int x =
            resPlot.x + static_cast<int>(std::lround(xN * static_cast<double>(resPlot.width)));
        const int y = resPlot.y + resPlot.height -
                      static_cast<int>(std::lround(yN * static_cast<double>(resPlot.height)));
        return cv::Point(x, y);
    };
    const cv::Scalar rgcol = calib::app::chart::gridLineColor();
    const cv::Scalar rtcol = calib::app::chart::minorTextColor();
    for (int a = 0; a <= axisMaxAngleDeg; a += xTickStep) {
        const auto p = toResPoint(static_cast<double>(a), 0.0);
        cv::line(resChart, cv::Point(p.x, resPlot.y), cv::Point(p.x, resPlot.y + resPlot.height),
                 rgcol, 1, cv::LINE_AA);
        std::string lab = std::to_string(a);
        int bl = 0;
        const cv::Size tsz = cv::getTextSize(lab, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bl);
        cv::putText(resChart, lab, cv::Point(p.x - tsz.width / 2, resPlot.y + resPlot.height + 24),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, rtcol, 1, cv::LINE_AA);
    }
    const int resPrec = calib::app::chart::yTickLabelPrecision(resYMax);
    for (int yi = 0; yi <= kYDivs; ++yi) {
        const double yv = resYMax * static_cast<double>(yi) / static_cast<double>(kYDivs);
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
    int resLegendY = resPlot.y + 22;
    const int resLegendX0 = resPlot.x + resPlot.width + 14;
    for (std::size_t i = 0; i < curves.size(); ++i) {
        const auto color = palette[i % palette.size()];
        std::vector<cv::Point> line{};
        line.reserve(curves[i].resolutionPoints.size());
        for (const auto &p : curves[i].resolutionPoints) {
            line.push_back(toResPoint(p.x, p.y));
        }
        if (line.size() >= 2) {
            cv::polylines(resChart, line, false, color, 2, cv::LINE_AA);
        }
        cv::line(resChart, cv::Point(resLegendX0, resLegendY),
                 cv::Point(resLegendX0 + 36, resLegendY), color, 3, cv::LINE_AA);
        cv::putText(resChart, curves[i].modelId, cv::Point(resLegendX0 + 44, resLegendY + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, cv::Scalar(34, 34, 38), 1, cv::LINE_AA);
        resLegendY += 22;
    }
    cv::imwrite(vizDir + "/compare_all_angular_resolution_vs_field_angle.png", resChart);
}

/** Expected inner points per frame for coverage heuristics (-1 if unknown / DoE). */
int expectedKeypointCount(const RunConfig &run) {
    // DoE has no fixed blob count; rows/cols from config apply to other targets only.
    if (run.targetId == "doe") {
        return -1;
    }
    if (run.targetId == "checkerboard" || run.targetId == "charuco" || run.targetId == "circular" ||
        run.targetId == "asymmetric_circles") {
        return std::max(0, run.planar.rows) * std::max(0, run.planar.cols);
    }
    if (run.targetId == "aruco_grid") {
        return std::max(0, run.planar.rows) * std::max(0, run.planar.cols) * 4;
    }
    return -1;
}

} // namespace

/** Create parent dirs for JSON/EEPROM; extra artifact dirs only when @p debug. */
static void ensureCalibrationOutputDirectories(bool debug) {
    auto ensureFileParent = [](const std::string &path) {
        if (path.empty()) {
            return;
        }
        const std::filesystem::path p(path);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path());
        }
    };
    ensureFileParent(default_output_paths::kJson);
    ensureFileParent(default_output_paths::kEeprom);
    if (!debug) {
        return;
    }
    ensureFileParent(default_output_paths::kComparisonJson);
    ensureFileParent(default_output_paths::kProfileJson);
    std::filesystem::create_directories(default_output_paths::kVizDir);
}

/** Remove stale compare-all debug artifacts so the GUI shows only fresh outputs. */
static void cleanCompareAllVizArtifactsIfPresent() {
    const std::filesystem::path vizDir(default_output_paths::kVizDir);
    if (!std::filesystem::exists(vizDir) || !std::filesystem::is_directory(vizDir)) {
        return;
    }
    auto rm = [](const std::filesystem::path &p) {
        std::error_code ec;
        std::filesystem::remove(p, ec);
    };
    // Only remove the compare-all generated artifacts (avoid deleting other debug plots).
    rm(vizDir / "compare_all_radius_vs_field_angle.csv");
    rm(vizDir / "compare_all_radius_vs_field_angle.png");
    rm(vizDir / "compare_all_angular_resolution_vs_field_angle.csv");
    rm(vizDir / "compare_all_angular_resolution_vs_field_angle.png");
    rm(vizDir / "compare_all_field_angle_error.csv");
    rm(vizDir / "compare_all_field_angle_error.png");
}

/** Entry: configure logging, build modules, detect, solve, write outputs. */
int main(int argc, char **argv) {
    using namespace calib;

    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--dump-default-config") {
            core::writeDefaultCalibrationRunConfigYaml(std::cout);
            return 0;
        }
    }
    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "--help" || a == "-h") {
            printUsage();
            return 0;
        }
    }

    const auto parsed = parseArgs(argc, argv);
    if (!parsed) {
        return 1;
    }
    const auto &run = parsed->config;
    const std::string &singleImagePath = parsed->singleImagePath;
    std::string cfgErr{};
    if (!core::validateCalibrationRunConfig(run, &cfgErr)) {
        std::cerr << "Invalid configuration: " << cfgErr << "\n";
        printUsage();
        return 1;
    }
    core::LogLevel level{};
    const std::string effectiveLogLevel = run.pipeline.debug ? "debug" : run.pipeline.logLevel;
    if (!core::parseLogLevel(effectiveLogLevel, level)) {
        std::cerr << "Invalid pipeline.log_level: " << run.pipeline.logLevel << "\n";
        printUsage();
        return 1;
    }
    core::setLogLevel(level);
    std::cout.setf(std::ios::unitbuf);
    std::cerr.setf(std::ios::unitbuf);
    core::log(core::LogLevel::Info, "CalibCore started");
    const auto wallStartWall = std::chrono::system_clock::now();

    // Keep compare-all debug plots/CSVs fresh (avoid mixing stale artifacts with new results).
    ensureCalibrationOutputDirectories(run.pipeline.debug);
    if (run.pipeline.debug && run.mode == "compare-all") {
        cleanCompareAllVizArtifactsIfPresent();
    }
    std::unordered_map<std::string, double> stageMs{};
    std::unordered_map<std::string, double> perModelSolveMs{};

    core::TargetFactoryOptions targetOptions{};
    if (!run.targetConfigPath.empty()) {
        core::log(core::LogLevel::Debug, "Loading target config from " + run.targetConfigPath);
        if (!calib::app::applyTargetConfigFile(run.targetConfigPath, run.targetId, targetOptions)) {
            return 1;
        }
    }
    applyRunGeometryOntoTargetOptions(run, targetOptions);

    std::shared_ptr<core::ITargetDetector> detector{};
    std::shared_ptr<core::ICameraModel> model{};
    std::shared_ptr<core::ISolverBackend> solver{};
    std::shared_ptr<core::IEepromLayout> eepromLayout{};
    try {
        core::log(core::LogLevel::Debug, "Creating modular components");
        detector = core::createTargetDetector(run.targetId, targetOptions, run);
        model = core::createCameraModel(run.cameraModelId);
        solver = core::createSolverBackend(run.solverId);
        eepromLayout = core::createEepromLayout(run.eepromLayoutId);
    } catch (const std::invalid_argument &ex) {
        std::cerr << ex.what() << "\n";
        printUsage();
        return 1;
    }

    core::log(core::LogLevel::Debug, "stage=load_frames_start");
    const auto tLoadStart = std::chrono::steady_clock::now();
    std::vector<std::pair<std::string, cv::Mat>> frames{};
    std::string inputDescription{};
    if (!singleImagePath.empty()) {
        const auto oneFrame = calib::app::loadSingleImage(singleImagePath);
        if (!oneFrame.has_value()) {
            std::cerr << "Failed to read image: " << singleImagePath << "\n";
            return 1;
        }
        inputDescription = "image: " + singleImagePath;
        frames.push_back(*std::move(oneFrame));
    } else {
        frames = calib::app::loadFrames(run.imagesDir, run.pipeline.cacheDecodedFrames,
                                        run.pipeline.decodedFrameCacheDir);
        inputDescription =
            "images_dir: " + run.imagesDir + " (" + std::to_string(frames.size()) + " frames)";
    }
    const auto tLoadMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - tLoadStart)
                             .count();
    stageMs["load_frames"] = static_cast<double>(tLoadMs);
    core::log(core::LogLevel::Info, "Frame load time: " + std::to_string(tLoadMs) + " ms");
    if (frames.empty()) {
        std::cerr << "No readable images found"
                  << (singleImagePath.empty() ? std::string(": ") + run.imagesDir : std::string())
                  << "\n";
        return 1;
    }
    core::log(core::LogLevel::Info, "Loaded frames: " + std::to_string(frames.size()));

    const int initialWidth = frames.front().second.cols;
    const int initialHeight = frames.front().second.rows;

    core::SolverOptions options = run.solver;

    std::vector<core::FrameObservations> detections{};
    detections.reserve(frames.size());
    std::vector<std::pair<std::string, cv::Mat>> framesForViz{};
    framesForViz.reserve(frames.size());
    core::ObservationSet detectionSet{};
    detectionSet.targetType = detector->id();
    const auto tDetectStart = std::chrono::steady_clock::now();
    core::log(core::LogLevel::Debug, "stage=detection_start");
    std::vector<std::optional<core::FrameObservations>> detectionResults{};
    (void)core::runParallelTargetDetection(detector, frames, run.pipeline, detectionResults);

    for (std::size_t i = 0; i < frames.size(); ++i) {
        auto maybeObs = std::move(detectionResults[i]);
        const auto &frameId = frames[i].first;
        if (!maybeObs.has_value()) {
            core::log(core::LogLevel::Warn, "Skipping frame (detection timed out): " + frameId);
            continue;
        }
        auto obs = std::move(*maybeObs);
        if (obs.keypoints.empty()) {
            core::log(core::LogLevel::Warn, "Skipping frame (no target points): " + frameId);
            continue;
        }
        core::log(core::LogLevel::Debug, "stage=detection_frame idx=" + std::to_string(i + 1) +
                                             "/" + std::to_string(frames.size()) +
                                             " frame=" + frameId +
                                             " keypoints=" + std::to_string(obs.keypoints.size()));
        framesForViz.push_back(frames[i]);
        detections.push_back(obs);
        detectionSet.frames.push_back(std::move(obs));
    }
    if (detectionSet.frames.empty()) {
        const std::string msg = "All frames were skipped (timeouts or no target). "
                                "Try increasing pipeline.detection_timeout_ms, relax frame-quality "
                                "gates, or remove bad images.";
        core::log(core::LogLevel::Error, msg);
        std::cerr << msg << "\n";
        return 1;
    }
    core::log(core::LogLevel::Info, "Using " + std::to_string(detectionSet.frames.size()) + " of " +
                                        std::to_string(frames.size()) +
                                        " loaded frames for calibration.");
    auto detectionQuality = detector->evaluate(detectionSet);
    if (detectionQuality.valid && run.pipeline.minConvexHullImageAreaRatio > 0.0) {
        if (auto hullErr = core::evaluateDetectionHullImageCoverage(
                detectionSet, run.pipeline.minConvexHullImageAreaRatio)) {
            detectionQuality.valid = false;
            detectionQuality.reason = std::move(*hullErr);
        }
    }
    const auto tDetectMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - tDetectStart)
                               .count();
    stageMs["detect_targets"] = static_cast<double>(tDetectMs);
    core::log(core::LogLevel::Info, "Detection time: " + std::to_string(tDetectMs) + " ms, valid=" +
                                        std::string(detectionQuality.valid ? "true" : "false") +
                                        ", reason=" + detectionQuality.reason);
    if (detectionQuality.valid) {
        core::warnIfBelowRecommendedFrameCount(*detector, detectionSet);
    }

    core::ObservationSet observationsForMetrics = detectionSet;
    int apriltagLayoutColumnsUsed = 0;

    core::CalibrationResult result{};
    std::shared_ptr<core::ICameraModel> resultModel = model;
    std::vector<std::pair<std::string, core::CalibrationResult>> compareAllRankedResults{};
    std::vector<double> compareAllMeanAbsPx{};
    std::optional<std::string> compareAllBestModelId{};
    if (!detectionQuality.valid) {
        result.converged = false;
        result.solverSummary = "Detection quality failed: " + detectionQuality.reason;
        result.parameters = calib::app::makeInitialParameters(*model, initialWidth, initialHeight);
        core::log(core::LogLevel::Warn, "stage=quality_gate_failed");
    } else if (run.mode == "compare-all") {
        const auto modelIds = core::availableCameraModelIds();
        auto termListForModel = [&](const std::string &mid) -> const std::vector<int> * {
            if (mid == "radial_poly_cam" && !run.compareAll.radialPolyForwardTerms.empty()) {
                return &run.compareAll.radialPolyForwardTerms;
            }
            if (mid == "opencv_fisheye" && !run.compareAll.opencvFisheyeForwardTerms.empty()) {
                return &run.compareAll.opencvFisheyeForwardTerms;
            }
            if (mid == "pinhole_radial_symmetric" &&
                !run.compareAll.pinholeRadialSymmetricForwardTerms.empty()) {
                return &run.compareAll.pinholeRadialSymmetricForwardTerms;
            }
            if (mid == "kannala_brandt_fisheye" &&
                !run.compareAll.kannalaBrandtFisheyeForwardTerms.empty()) {
                return &run.compareAll.kannalaBrandtFisheyeForwardTerms;
            }
            if (mid == "brown_conrady_thin_prism" &&
                !run.compareAll.brownConradyThinPrismForwardTerms.empty()) {
                return &run.compareAll.brownConradyThinPrismForwardTerms;
            }
            return nullptr;
        };

        std::size_t totalCompareRuns = 0;
        for (const auto &mid : modelIds) {
            const auto *terms = termListForModel(mid);
            totalCompareRuns += (terms != nullptr) ? terms->size() : 1U;
        }
        std::cout << "compare-all: total models to solve: " << totalCompareRuns << "\n";
        core::log(core::LogLevel::Info,
                  "compare-all: total models to solve: " + std::to_string(totalCompareRuns));

        compareAllRankedResults.reserve(totalCompareRuns);
        std::size_t compareRunIndex = 0;
        for (const auto &modelId : modelIds) {
            const auto *terms = termListForModel(modelId);
            if (terms == nullptr) {
                ++compareRunIndex;
                auto candidateModel = core::createCameraModel(modelId);
                core::CalibrationProblem problem{};
                problem.observations = detectionSet;
                problem.initialParameters =
                    calib::app::makeInitialParameters(*candidateModel, initialWidth, initialHeight);

                core::ProjectionModelAdapter projectionModel{};
                projectionModel.modelId = candidateModel->id();
                projectionModel.project =
                    [cameraModel = candidateModel](const core::Vec3 &pointInCamera,
                                                   const core::ParameterBlock &parameters) {
                        return cameraModel->project(pointInCamera, parameters);
                    };

                {
                    std::ostringstream msg{};
                    msg << "compare-all: solving model [" << compareRunIndex << "/"
                        << totalCompareRuns << "] " << modelId;
                    core::log(core::LogLevel::Info, msg.str());
                    std::cout << msg.str() << "\n";
                }
                const auto tModelSolveStart = std::chrono::steady_clock::now();
                auto candidateResult = solver->solve(problem, projectionModel, options);
                const auto tModelSolveMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                               std::chrono::steady_clock::now() - tModelSolveStart)
                                               .count();
                perModelSolveMs[modelId] = static_cast<double>(tModelSolveMs);
                compareAllRankedResults.emplace_back(modelId, std::move(candidateResult));
                continue;
            }

            for (int nTerms : *terms) {
                ++compareRunIndex;
                auto candidateModel = core::createCameraModel(modelId);
                core::CalibrationProblem problem{};
                problem.observations = detectionSet;
                problem.initialParameters = calib::app::makeInitialParameters(
                    *candidateModel, initialWidth, initialHeight, static_cast<std::size_t>(nTerms));

                core::ProjectionModelAdapter projectionModel{};
                projectionModel.modelId = candidateModel->id();
                projectionModel.project =
                    [cameraModel = candidateModel](const core::Vec3 &pointInCamera,
                                                   const core::ParameterBlock &parameters) {
                        return cameraModel->project(pointInCamera, parameters);
                    };

                const std::string label = modelId + "_" + std::to_string(nTerms);
                {
                    std::ostringstream msg{};
                    msg << "compare-all: solving model [" << compareRunIndex << "/"
                        << totalCompareRuns << "] " << label;
                    core::log(core::LogLevel::Info, msg.str());
                    std::cout << msg.str() << "\n";
                }
                const auto tModelSolveStart = std::chrono::steady_clock::now();
                auto candidateResult = solver->solve(problem, projectionModel, options);
                const auto tModelSolveMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                               std::chrono::steady_clock::now() - tModelSolveStart)
                                               .count();
                perModelSolveMs[label] = static_cast<double>(tModelSolveMs);
                compareAllRankedResults.emplace_back(label, std::move(candidateResult));
            }
        }

        compareAllMeanAbsPx =
            computeMeanAbsPxForCompareAllRows(detectionSet, compareAllRankedResults);
        reorderCompareAllByMeanAbs(compareAllRankedResults, compareAllMeanAbsPx);

        std::cout << "Camera model analysis (best first by mean abs reprojection error, MAE):\n";
        for (std::size_t i = 0; i < compareAllRankedResults.size(); ++i) {
            const auto &[modelId, r] = compareAllRankedResults[i];
            std::cout << "  - " << modelId << " | converged=" << (r.converged ? "yes" : "no")
                      << " | mae=";
            if (i < compareAllMeanAbsPx.size() && std::isfinite(compareAllMeanAbsPx[i])) {
                std::cout << compareAllMeanAbsPx[i];
            } else {
                std::cout << "n/a";
            }
            std::cout << " | rms=" << r.quality.rmsReprojectionError
                      << " | max=" << r.quality.maxReprojectionError << "\n";
        }

        const auto bestModelId = compareAllRankedResults.front().first;
        result = compareAllRankedResults.front().second;
        resultModel = core::createCameraModel(baseCameraModelIdFromCompareAllLabel(bestModelId));
        compareAllBestModelId = bestModelId;
        std::cout << "Best model: " << bestModelId << "\n";

        if (run.pipeline.debug) {
            std::ofstream out(default_output_paths::kComparisonJson, std::ios::binary);
            out << toComparisonJson(compareAllRankedResults, &compareAllMeanAbsPx,
                                    &perModelSolveMs);
            core::log(core::LogLevel::Info, "Wrote model comparison JSON: " +
                                                std::string(default_output_paths::kComparisonJson));
        }
        double totalCompareSolve = 0.0;
        for (const auto &[_, ms] : perModelSolveMs)
            totalCompareSolve += ms;
        stageMs["solve_compare_all"] = totalCompareSolve;
    } else {
        core::ParameterBlock initialPb{};
        if (run.mode == "validate-intrinsics") {
            std::string refErr{};
            if (!calib::app::loadParameterBlockFromCalibrationResultJson(
                    run.referenceCalibrationJsonPath, initialPb, &refErr)) {
                std::cerr << "Failed to load reference calibration JSON: " << refErr << "\n";
                return 1;
            }
            if (!calib::app::parameterBlockMatchesCameraModel(initialPb, *model, &refErr)) {
                std::cerr << "Reference calibration does not match configured camera model: "
                          << refErr << "\n";
                return 1;
            }
            std::cout << "validate-intrinsics: optimizing poses only; intrinsics loaded from "
                      << run.referenceCalibrationJsonPath << "\n";
            core::log(core::LogLevel::Info,
                      "validate-intrinsics: using fixed intrinsics from reference JSON");
        } else {
            initialPb = calib::app::makeInitialParameters(*model, initialWidth, initialHeight);
        }

        core::ProjectionModelAdapter projectionModel{};
        projectionModel.modelId = model->id();
        projectionModel.project = [cameraModel = model](const core::Vec3 &pointInCamera,
                                                        const core::ParameterBlock &parameters) {
            return cameraModel->project(pointInCamera, parameters);
        };

        core::log(core::LogLevel::Debug, "stage=solver_start");
        const auto tSolveStart = std::chrono::steady_clock::now();
        if (run.targetId == "apriltag") {
            const std::size_t uniqueTags = calib::app::countUniqueAprilTags(detectionSet.frames);
            std::vector<int> candidateCols{};
            if (targetOptions.aprilTagLayoutColumns > 0) {
                candidateCols.push_back(targetOptions.aprilTagLayoutColumns);
            }
            const int autoMax = std::max(2, std::min(20, static_cast<int>(uniqueTags)));
            for (int c = 2; c <= autoMax; ++c) {
                if (std::find(candidateCols.begin(), candidateCols.end(), c) ==
                    candidateCols.end()) {
                    candidateCols.push_back(c);
                }
            }

            bool haveBest = false;
            core::CalibrationResult best{};
            int bestCols =
                candidateCols.empty() ? targetOptions.aprilTagLayoutColumns : candidateCols.front();
            for (const int cols : candidateCols) {
                auto candidateFrames = detectionSet.frames;
                calib::app::remapAprilTagGeometry(candidateFrames, targetOptions.tagSizeMeters,
                                                  targetOptions.tagSpacingMeters, cols);

                core::CalibrationProblem problem{};
                problem.observations.targetType = detectionSet.targetType;
                problem.observations.frames = std::move(candidateFrames);
                problem.initialParameters = initialPb;
                auto candidate = solver->solve(problem, projectionModel, options);
                core::log(core::LogLevel::Debug,
                          "apriltag.autolayout: cols=" + std::to_string(cols) +
                              " converged=" + std::string(candidate.converged ? "true" : "false") +
                              " rms=" + std::to_string(candidate.quality.rmsReprojectionError));
                if (!haveBest || (candidate.converged && !best.converged) ||
                    (candidate.converged == best.converged &&
                     candidate.quality.rmsReprojectionError < best.quality.rmsReprojectionError)) {
                    best = std::move(candidate);
                    bestCols = cols;
                    haveBest = true;
                }
            }
            result = best;
            observationsForMetrics = detectionSet;
            calib::app::remapAprilTagGeometry(observationsForMetrics.frames,
                                              targetOptions.tagSizeMeters,
                                              targetOptions.tagSpacingMeters, bestCols);
            apriltagLayoutColumnsUsed = bestCols;
            core::log(core::LogLevel::Info,
                      "apriltag.autolayout: selected layout_columns=" + std::to_string(bestCols));
        } else {
            core::CalibrationProblem problem{};
            problem.observations = detectionSet;
            problem.initialParameters = initialPb;
            result = solver->solve(problem, projectionModel, options);
        }
        const auto tSolveMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - tSolveStart)
                                  .count();
        stageMs["solve_single"] = static_cast<double>(tSolveMs);
        core::log(core::LogLevel::Info, "Solve time: " + std::to_string(tSolveMs) + " ms");
    }

    core::ProjectionModelAdapter projectionForMetrics{};
    projectionForMetrics.modelId = resultModel->id();
    projectionForMetrics.project = [resultModel](const core::Vec3 &p,
                                                 const core::ParameterBlock &pb) {
        return resultModel->project(p, pb);
    };

    core::ReprojectionErrorDistribution dist{};
    if (detectionQuality.valid && !result.frameDiagnostics.empty()) {
        dist = core::computeReprojectionErrorDistribution(
            observationsForMetrics, result, projectionForMetrics, detectionSet.targetType);
    }

    std::string fovNote{};
    core::RectilinearFovDegrees fovDeg{};
    if (core::isRectilinearFovReportingApplicable(result.parameters.cameraModelId)) {
        fovDeg = core::computePinholeRectilinearFovDegrees(
            result.parameters.intrinsics.fx, result.parameters.intrinsics.fy,
            result.parameters.intrinsics.cx, result.parameters.intrinsics.cy,
            result.parameters.intrinsics.skew, initialWidth, initialHeight, &fovNote);
        if (!fovDeg.applicable) {
            fovNote = "FOV computation returned not applicable.";
        }
    } else {
        fovNote = "FOV not reported for this camera model.";
        fovDeg.applicable = false;
    }

    if (run.pipeline.debug) {
        core::log(core::LogLevel::Debug, "stage=visualisation_start");
        const auto tVizStart = std::chrono::steady_clock::now();
        calib::app::viz::writeVisualizationArtifacts(
            default_output_paths::kVizDir, framesForViz, detections, detectionQuality,
            expectedKeypointCount(run), result, resultModel, run.targetId, run.planar.rows,
            run.planar.cols);
        if (run.mode == "compare-all") {
            writeCompareAllDistortionVisualization(default_output_paths::kVizDir,
                                                   compareAllRankedResults, detections);
        }
        const auto tVizMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - tVizStart)
                                .count();
        stageMs["visualisation"] = static_cast<double>(tVizMs);
        core::log(core::LogLevel::Info, "Visualisation time: " + std::to_string(tVizMs) + " ms");
    }

    const auto wallEndWall = std::chrono::system_clock::now();

    bool imageSizeMixed = false;
    for (const auto &fr : framesForViz) {
        if (fr.second.cols != initialWidth || fr.second.rows != initialHeight) {
            imageSizeMixed = true;
            break;
        }
    }

    calib::app::CalibrationRunReport report{};
    report.cfg = &run;
    report.inputDescription = inputDescription;
    report.detectionQuality = detectionQuality;
    report.captureRequirements = detector->captureRequirements();
    report.wallStart = wallStartWall;
    report.wallEnd = wallEndWall;
    report.stageMs = stageMs;
    report.imageWidth = initialWidth;
    report.imageHeight = initialHeight;
    report.imageSizeMixed = imageSizeMixed;
    report.compareAllBestModelId = compareAllBestModelId;
    report.apriltagLayoutColumnsUsed = apriltagLayoutColumnsUsed;
    if (run.targetId == "apriltag") {
        report.uniqueAprilTagCount = calib::app::countUniqueAprilTags(detectionSet.frames);
    }
    report.applicationVersion = CALIBCORE_VERSION_STRING;

    std::size_t eepromBytesWritten = 0;
    std::optional<std::uint32_t> eepromCrc32Out;
    if (result.converged && run.mode != "validate-intrinsics") {
        const std::vector<std::uint8_t> eepromData = eepromLayout->encode(result);
        eepromBytesWritten = eepromData.size();
        eepromCrc32Out = calib::eeprom::crc32(eepromData);
        std::ofstream eepromOut(default_output_paths::kEeprom, std::ios::binary);
        eepromOut.write(reinterpret_cast<const char *>(eepromData.data()),
                        static_cast<std::streamsize>(eepromData.size()));
        core::log(core::LogLevel::Debug,
                  "Wrote eeprom to " + std::string(default_output_paths::kEeprom));
    } else {
        if (run.mode == "validate-intrinsics") {
            std::cout
                << "Skipped EEPROM write (validate-intrinsics uses reference intrinsics only)\n";
        } else {
            std::cout << "Skipped EEPROM write (calibration did not converge)\n";
        }
    }

    const std::string json = calib::app::toJsonCalibrationReport(
        report, result, dist.valid ? &dist : nullptr, &fovDeg, fovNote, options, frames.size(),
        eepromCrc32Out, eepromBytesWritten);
    {
        std::ofstream out(default_output_paths::kJson, std::ios::binary);
        out << json;
    }
    core::log(core::LogLevel::Debug, "Wrote json to " + std::string(default_output_paths::kJson));

    std::cout << "Wrote JSON: " << default_output_paths::kJson << "\n";
    if (run.mode == "compare-all" && run.pipeline.debug) {
        std::cout << "Wrote camera model analysis JSON: " << default_output_paths::kComparisonJson
                  << "\n";
    }
    if (eepromBytesWritten > 0) {
        std::cout << "Wrote EEPROM: " << default_output_paths::kEeprom << " (" << eepromBytesWritten
                  << " bytes)\n";
    }

    calib::app::printCalibrationReportFull(report, result, resultModel.get(),
                                           dist.valid ? &dist : nullptr, &fovDeg, fovNote, options,
                                           frames.size(), eepromCrc32Out, eepromBytesWritten);
    if (run.pipeline.debug) {
        std::cout << "Wrote visualisations: " << default_output_paths::kVizDir << "\n";
        std::ofstream p(default_output_paths::kProfileJson, std::ios::binary);
        p << "{\n  \"stages_ms\": {\n";
        bool first = true;
        for (const auto &[k, v] : stageMs) {
            if (!first)
                p << ",\n";
            p << "    \"" << k << "\": " << v;
            first = false;
        }
        p << "\n  },\n  \"per_model_solve_ms\": {\n";
        first = true;
        for (const auto &[k, v] : perModelSolveMs) {
            if (!first)
                p << ",\n";
            p << "    \"" << k << "\": " << v;
            first = false;
        }
        p << "\n  }\n}\n";
        std::cout << "Wrote runtime profile: " << default_output_paths::kProfileJson << "\n";
    }
    core::log(core::LogLevel::Info, "CalibCore finished");
    return result.converged ? 0 : 1;
}
