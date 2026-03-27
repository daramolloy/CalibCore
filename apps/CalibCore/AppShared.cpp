/**
 * @file AppShared.cpp
 * @brief Implementations for @ref AppShared.hpp.
 */
#include "AppShared.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <opencv2/core/persistence.hpp>
#include <opencv2/imgcodecs.hpp>

#include "calib/core/CalibrationRunConfig.hpp"
#include "calib/core/ModuleFactory.hpp"
#include "calib/core/ReprojectionMetrics.hpp"
#include "calib/core/Types.hpp"
#include "calib/core/interfaces/ICameraModel.hpp"

namespace calib::app {

bool readOptionalFloat(const cv::FileNode &node, const char *key, float &outValue) {
    if (node.empty()) {
        return false;
    }
    const auto field = node[key];
    if (field.empty()) {
        return false;
    }
    outValue = static_cast<float>(field.real());
    return true;
}

bool readOptionalInt(const cv::FileNode &node, const char *key, int &outValue) {
    if (node.empty()) {
        return false;
    }
    const auto field = node[key];
    if (field.empty()) {
        return false;
    }
    outValue = static_cast<int>(field);
    return true;
}

bool applyTargetConfigFile(const std::string &path, const std::string &targetId,
                           calib::core::TargetFactoryOptions &options) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Failed to open target config: " << path << "\n";
        return false;
    }

    const cv::FileNode root = fs.root();
    const cv::FileNode common = root["common"];
    readOptionalInt(common, "rows", options.rows);
    readOptionalInt(common, "cols", options.cols);
    readOptionalFloat(common, "square_size_m", options.squareSizeMeters);

    const cv::FileNode targetNode = root[targetId];
    if (targetId != "doe") {
        readOptionalInt(targetNode, "rows", options.rows);
        readOptionalInt(targetNode, "cols", options.cols);
    }
    readOptionalFloat(targetNode, "square_size_m", options.squareSizeMeters);
    readOptionalFloat(targetNode, "marker_size_m", options.markerSizeMeters);
    readOptionalFloat(targetNode, "tag_size_m", options.tagSizeMeters);
    readOptionalFloat(targetNode, "tag_spacing_m", options.tagSpacingMeters);
    readOptionalInt(targetNode, "layout_columns", options.aprilTagLayoutColumns);
    readOptionalInt(targetNode, "layout_rows", options.aprilTagLayoutRows);
    readOptionalFloat(targetNode, "lambda_um", options.doEWavelengthUm);
    readOptionalFloat(targetNode, "period_x_um", options.doEPeriodXUm);
    readOptionalFloat(targetNode, "period_y_um", options.doEPeriodYUm);
    return true;
}

std::vector<std::pair<std::string, cv::Mat>>
loadFrames(const std::string &imagesDir, bool cacheDecodedFrames, const std::string &cacheDir) {
    std::vector<std::pair<std::string, cv::Mat>> frames{};
    std::vector<std::filesystem::path> paths{};

    for (const auto &entry : std::filesystem::directory_iterator(imagesDir)) {
        if (entry.is_regular_file()) {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    if (cacheDecodedFrames) {
        std::filesystem::create_directories(cacheDir);
    }

    for (const auto &p : paths) {
        cv::Mat img{};
        auto sanitizeForCache = [](std::string name) {
            for (char &c : name) {
                if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '\"' ||
                    c == '<' || c == '>' || c == '|') {
                    c = '_';
                }
            }
            return name;
        };
        const auto sourceStamp =
            std::to_string(std::filesystem::last_write_time(p).time_since_epoch().count());
        const auto cachedName =
            cacheDir + "/" + sanitizeForCache(p.filename().string() + "_" + sourceStamp) + ".png";
        if (cacheDecodedFrames && std::filesystem::exists(cachedName)) {
            img = cv::imread(cachedName, cv::IMREAD_COLOR);
            if (!img.empty()) {
                frames.emplace_back(p.filename().string(), img);
                continue;
            }
        }
#if defined(__linux__)
        fflush(stderr);
        const int savedStderr = dup(fileno(stderr));
        const int devNull = open("/dev/null", O_WRONLY);
        if (savedStderr >= 0 && devNull >= 0) {
            dup2(devNull, fileno(stderr));
        }
        img = cv::imread(p.string(), cv::IMREAD_COLOR);
        fflush(stderr);
        if (savedStderr >= 0) {
            dup2(savedStderr, fileno(stderr));
            close(savedStderr);
        }
        if (devNull >= 0) {
            close(devNull);
        }
#else
        img = cv::imread(p.string(), cv::IMREAD_COLOR);
#endif
        if (!img.empty()) {
            if (cacheDecodedFrames) {
                cv::imwrite(cachedName, img);
            }
            frames.emplace_back(p.filename().string(), img);
        }
    }
    return frames;
}

std::optional<std::pair<std::string, cv::Mat>> loadSingleImage(const std::string &imagePath) {
    const std::filesystem::path p(imagePath);
    if (!std::filesystem::is_regular_file(p)) {
        return std::nullopt;
    }
    cv::Mat img{};
#if defined(__linux__)
    fflush(stderr);
    const int savedStderr = dup(fileno(stderr));
    const int devNull = open("/dev/null", O_WRONLY);
    if (savedStderr >= 0 && devNull >= 0) {
        dup2(devNull, fileno(stderr));
    }
    img = cv::imread(p.string(), cv::IMREAD_COLOR);
    fflush(stderr);
    if (savedStderr >= 0) {
        dup2(savedStderr, fileno(stderr));
        close(savedStderr);
    }
    if (devNull >= 0) {
        close(devNull);
    }
#else
    img = cv::imread(p.string(), cv::IMREAD_COLOR);
#endif
    if (img.empty()) {
        return std::nullopt;
    }
    return std::pair<std::string, cv::Mat>{p.filename().string(), std::move(img)};
}

namespace {

[[nodiscard]] std::string escapeJsonString(const std::string &s) {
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
}

[[nodiscard]] std::string formatUtcIsoUtc(const std::chrono::system_clock::time_point &tp) {
    const std::time_t t = std::chrono::system_clock::to_time_t(tp);
    std::tm tmBuf{};
#if defined(_WIN32)
    gmtime_s(&tmBuf, &t);
#else
    gmtime_r(&t, &tmBuf);
#endif
    char buf[64]{};
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmBuf);
    return std::string(buf);
}

[[nodiscard]] double angleAxisNormDegrees(const calib::core::Vec3 &r) {
    const double n = std::sqrt(r.x * r.x + r.y * r.y + r.z * r.z);
    return n * 180.0 / 3.14159265358979323846;
}

[[nodiscard]] double translationNorm(const calib::core::Vec3 &t) {
    return std::sqrt(t.x * t.x + t.y * t.y + t.z * t.z);
}

[[nodiscard]] double distortionL2Norm(const std::vector<double> &c) {
    double s = 0.0;
    for (double x : c) {
        s += x * x;
    }
    return std::sqrt(s);
}

} // namespace

std::string toJsonCalibrationReport(
    const CalibrationRunReport &report, const calib::core::CalibrationResult &result,
    const calib::core::ReprojectionErrorDistribution *dist,
    const calib::core::RectilinearFovDegrees *fovDeg, const std::string &fovNote,
    const calib::core::SolverOptions &solverOpts, const std::size_t frameCountLoaded,
    const std::optional<std::uint32_t> &eepromCrc32, const std::size_t eepromBytesWritten) {
    auto writeArray = [&](std::ostringstream &os, const std::vector<double> &values, int indent) {
        std::string pad(static_cast<std::size_t>(indent), ' ');
        os << "[\n";
        for (std::size_t i = 0; i < values.size(); ++i) {
            os << pad << "  " << values[i];
            if (i + 1 < values.size()) {
                os << ",";
            }
            os << "\n";
        }
        os << pad << "]";
    };

    std::ostringstream os{};
    os << std::fixed << std::setprecision(8);
    os << "{\n";
    os << "  \"application\": {\n";
    os << "    \"version\": \"" << escapeJsonString(report.applicationVersion) << "\",\n";
    os << "    \"gitCommit\": \"" << escapeJsonString(report.gitCommitHash) << "\"\n";
    os << "  },\n";
    os << "  \"wallClock\": {\n";
    os << "    \"startUtc\": \"" << formatUtcIsoUtc(report.wallStart) << "\",\n";
    os << "    \"endUtc\": \"" << formatUtcIsoUtc(report.wallEnd) << "\",\n";
    const auto wallMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(report.wallEnd - report.wallStart)
            .count();
    os << "    \"elapsedMs\": " << wallMs << "\n";
    os << "  },\n";
    if (report.cfg != nullptr) {
        const auto &cfg = *report.cfg;
        os << "  \"run\": {\n";
        os << "    \"configPath\": \"" << escapeJsonString(cfg.loadedFromPath) << "\",\n";
        os << "    \"mode\": \"" << escapeJsonString(cfg.mode) << "\",\n";
        os << "    \"targetId\": \"" << escapeJsonString(cfg.targetId) << "\",\n";
        os << "    \"cameraModelId\": \"" << escapeJsonString(cfg.cameraModelId) << "\",\n";
        os << "    \"solverId\": \"" << escapeJsonString(cfg.solverId) << "\",\n";
        os << "    \"eepromLayoutId\": \"" << escapeJsonString(cfg.eepromLayoutId) << "\",\n";
        if (!cfg.referenceCalibrationJsonPath.empty()) {
            os << "    \"referenceCalibrationJson\": \""
               << escapeJsonString(cfg.referenceCalibrationJsonPath) << "\",\n";
        }
        if (report.compareAllBestModelId.has_value()) {
            os << "    \"compareAllSelectedModelId\": \""
               << escapeJsonString(*report.compareAllBestModelId) << "\",\n";
        }
        os << "    \"pipeline\": {\n";
        os << "      \"detectionTimeoutMs\": " << cfg.pipeline.detectionTimeoutMs << ",\n";
        os << "      \"parallelDetections\": "
           << (cfg.pipeline.parallelDetections ? "true" : "false") << ",\n";
        os << "      \"detectWorkers\": " << cfg.pipeline.detectWorkers << ",\n";
        os << "      \"debug\": " << (cfg.pipeline.debug ? "true" : "false") << ",\n";
        os << "      \"logLevel\": \"" << escapeJsonString(cfg.pipeline.logLevel) << "\",\n";
        os << "      \"frameQuality\": {\n";
        os << "        \"minLaplacianVariance\": " << cfg.pipeline.frameQuality.minLaplacianVariance
           << ",\n";
        os << "        \"minMeanLuma\": " << cfg.pipeline.frameQuality.minMeanLuma << ",\n";
        os << "        \"maxMeanLuma\": " << cfg.pipeline.frameQuality.maxMeanLuma << ",\n";
        os << "        \"claheEnabled\": "
           << (cfg.pipeline.frameQuality.claheEnabled ? "true" : "false") << "\n";
        os << "      },\n";
        os << "      \"checkerboard\": {\n";
        os << "        \"maxQuadAngleDeviationDeg\": "
           << cfg.pipeline.checkerboard.maxQuadAngleDeviationDeg << ",\n";
        os << "        \"maxSideLengthRatio\": " << cfg.pipeline.checkerboard.maxSideLengthRatio
           << ",\n";
        os << "        \"maxHomographyRmsPx\": " << cfg.pipeline.checkerboard.maxHomographyRmsPx
           << "\n";
        os << "      }\n";
        os << "    }\n";
        os << "  },\n";
    }
    os << "  \"input\": {\n";
    os << "    \"description\": \"" << escapeJsonString(report.inputDescription) << "\",\n";
    os << "    \"frameCount\": " << frameCountLoaded << ",\n";
    os << "    \"imageWidth\": " << report.imageWidth << ",\n";
    os << "    \"imageHeight\": " << report.imageHeight << ",\n";
    os << "    \"imageSizeMixed\": " << (report.imageSizeMixed ? "true" : "false") << "\n";
    os << "  },\n";
    os << "  \"detection\": {\n";
    os << "    \"valid\": " << (report.detectionQuality.valid ? "true" : "false") << ",\n";
    os << "    \"score\": " << report.detectionQuality.score << ",\n";
    os << "    \"reason\": \"" << escapeJsonString(report.detectionQuality.reason) << "\",\n";
    os << "    \"capturePolicy\": \"";
    switch (report.captureRequirements.policy) {
    case calib::core::CaptureRequirements::Policy::SingleFrame:
        os << "single_frame";
        break;
    case calib::core::CaptureRequirements::Policy::MultiFrame:
        os << "multi_frame";
        break;
    case calib::core::CaptureRequirements::Policy::SequenceWithDiversity:
        os << "sequence_with_diversity";
        break;
    }
    os << "\",\n";
    os << "    \"recommendedMinFrames\": " << report.captureRequirements.minFrames << "\n";
    os << "  },\n";
    if (report.apriltagLayoutColumnsUsed > 0) {
        os << "  \"apriltag\": {\n";
        os << "    \"layoutColumnsUsed\": " << report.apriltagLayoutColumnsUsed << ",\n";
        os << "    \"uniqueTagCount\": " << report.uniqueAprilTagCount << "\n";
        os << "  },\n";
    }
    os << "  \"converged\": " << (result.converged ? "true" : "false") << ",\n";
    os << "  \"solverSummary\": \"" << escapeJsonString(result.solverSummary) << "\",\n";
    os << "  \"solverOptions\": {\n";
    os << "    \"maxIterations\": " << solverOpts.maxIterations << ",\n";
    os << "    \"useRobustLoss\": " << (solverOpts.useRobustLoss ? "true" : "false") << ",\n";
    os << "    \"robustLossScale\": " << solverOpts.robustLossScale << ",\n";
    os << "    \"enableOutlierRejection\": "
       << (solverOpts.enableOutlierRejection ? "true" : "false") << ",\n";
    os << "    \"outlierPercentile\": " << solverOpts.outlierPercentile << ",\n";
    os << "    \"outlierThresholdFloorPx\": " << solverOpts.outlierThresholdFloorPx << ",\n";
    os << "    \"fixIntrinsicsAndDistortion\": "
       << (solverOpts.fixIntrinsicsAndDistortion ? "true" : "false") << ",\n";
    os << "    \"enableFrameOutlierRejection\": "
       << (solverOpts.enableFrameOutlierRejection ? "true" : "false") << ",\n";
    os << "    \"frameOutlierMaxPasses\": " << solverOpts.frameOutlierMaxPasses << ",\n";
    os << "    \"frameOutlierRmsMedianMultiplier\": " << solverOpts.frameOutlierRmsMedianMultiplier
       << ",\n";
    os << "    \"frameOutlierMinAbsoluteRmsPx\": " << solverOpts.frameOutlierMinAbsoluteRmsPx
       << ",\n";
    os << "    \"frameOutlierMinRemainingFrames\": " << solverOpts.frameOutlierMinRemainingFrames
       << ",\n";
    os << "    \"computeIntrinsicCovariance\": "
       << (solverOpts.computeIntrinsicCovariance ? "true" : "false") << "\n";
    os << "  },\n";
    os << "  \"quality\": {\n";
    os << "    \"rmsReprojectionError\": " << result.quality.rmsReprojectionError << ",\n";
    os << "    \"maxReprojectionError\": " << result.quality.maxReprojectionError << "\n";
    os << "  },\n";
    if (solverOpts.computeIntrinsicCovariance) {
        os << "  \"intrinsicUncertainty\": {\n";
        os << "    \"valid\": " << (result.intrinsicUncertainty.valid ? "true" : "false") << ",\n";
        os << "    \"failureReason\": \""
           << escapeJsonString(result.intrinsicUncertainty.failureReason) << "\"";
        if (result.intrinsicUncertainty.valid) {
            os << ",\n";
            os << "    \"fxStdDev\": " << result.intrinsicUncertainty.fxStdDev << ",\n";
            os << "    \"fyStdDev\": " << result.intrinsicUncertainty.fyStdDev << ",\n";
            os << "    \"cxStdDev\": " << result.intrinsicUncertainty.cxStdDev << ",\n";
            os << "    \"cyStdDev\": " << result.intrinsicUncertainty.cyStdDev << ",\n";
            os << "    \"skewStdDev\": " << result.intrinsicUncertainty.skewStdDev << ",\n";
            os << "    \"forwardDistortionStdDev\": ";
            writeArray(os, result.intrinsicUncertainty.forwardDistortionStdDev, 4);
            os << ",\n";
            os << "    \"intrinsicsStdDevSpreadRatio\": "
               << result.intrinsicUncertainty.intrinsicsStdDevSpreadRatio << "\n";
        } else {
            os << "\n";
        }
        os << "  },\n";
    }
    if (dist != nullptr && dist->valid) {
        os << "  \"reprojectionResiduals\": {\n";
        os << "    \"definition\": \"Euclidean pixel distance |projected - observed|\",\n";
        os << "    \"totalPoints\": " << dist->totalPoints << ",\n";
        os << "    \"frameCount\": " << dist->frameCount << ",\n";
        os << "    \"rmsPx\": " << dist->rmsPx << ",\n";
        os << "    \"meanAbsPx\": " << dist->meanAbsPx << ",\n";
        os << "    \"medianAbsPx\": " << dist->medianAbsPx << ",\n";
        os << "    \"stdDevAbsPx\": " << dist->stdDevAbsPx << ",\n";
        os << "    \"minAbsPx\": " << dist->minAbsPx << ",\n";
        os << "    \"maxAbsPx\": " << dist->maxAbsPx << ",\n";
        os << "    \"p90AbsPx\": " << dist->p90AbsPx << ",\n";
        os << "    \"p95AbsPx\": " << dist->p95AbsPx << ",\n";
        os << "    \"p99AbsPx\": " << dist->p99AbsPx << "\n";
        os << "  },\n";
    }
    if (fovDeg != nullptr) {
        os << "  \"fieldOfViewDegrees\": {\n";
        os << "    \"applicable\": " << (fovDeg->applicable ? "true" : "false") << ",\n";
        os << "    \"horizontal\": " << fovDeg->horizontal << ",\n";
        os << "    \"vertical\": " << fovDeg->vertical << ",\n";
        os << "    \"diagonal\": " << fovDeg->diagonal << ",\n";
        os << "    \"note\": \"" << escapeJsonString(fovNote) << "\"\n";
        os << "  },\n";
    }
    os << "  \"intrinsicModelId\": \"" << escapeJsonString(result.parameters.cameraModelId)
       << "\",\n";
    os << "  \"principalPointOffsetFromCenterPx\": {\n";
    const double w = static_cast<double>(report.imageWidth);
    const double h = static_cast<double>(report.imageHeight);
    os << "    \"x\": " << (result.parameters.intrinsics.cx - 0.5 * (w - 1.0)) << ",\n";
    os << "    \"y\": " << (result.parameters.intrinsics.cy - 0.5 * (h - 1.0)) << "\n";
    os << "  },\n";
    os << "  \"intrinsics\": {\n";
    os << "    \"fx\": " << result.parameters.intrinsics.fx << ",\n";
    os << "    \"fy\": " << result.parameters.intrinsics.fy << ",\n";
    os << "    \"cx\": " << result.parameters.intrinsics.cx << ",\n";
    os << "    \"cy\": " << result.parameters.intrinsics.cy << ",\n";
    os << "    \"skew\": " << result.parameters.intrinsics.skew << ",\n";
    os << "    \"fxOverFy\": "
       << (result.parameters.intrinsics.fy > 1e-12
               ? result.parameters.intrinsics.fx / result.parameters.intrinsics.fy
               : 0.0)
       << ",\n";
    os << "    \"effectiveFocalLengthPx\": "
       << (0.5 * (result.parameters.intrinsics.fx + result.parameters.intrinsics.fy)) << "\n";
    os << "  },\n";
    os << "  \"forwardDistortion\": ";
    writeArray(os, result.parameters.forwardDistortion.coefficients, 2);
    os << ",\n";
    os << "  \"backwardUndistortion\": ";
    writeArray(os, result.parameters.backwardUndistortion.coefficients, 2);
    os << ",\n";
    os << "  \"frameDiagnostics\": [\n";
    for (std::size_t i = 0; i < result.frameDiagnostics.size(); ++i) {
        const auto &fd = result.frameDiagnostics[i];
        os << "    {\n";
        os << "      \"frameId\": \"" << escapeJsonString(fd.frameId) << "\",\n";
        os << "      \"pointCount\": " << fd.pointCount << ",\n";
        os << "      \"rmsReprojectionError\": " << fd.rmsReprojectionError << ",\n";
        os << "      \"maxReprojectionError\": " << fd.maxReprojectionError << ",\n";
        if (dist != nullptr && i < dist->perFrameMeanAbsPx.size()) {
            os << "      \"meanAbsReprojectionError\": " << dist->perFrameMeanAbsPx[i] << ",\n";
        }
        os << "      \"rotationAngleDeg\": " << angleAxisNormDegrees(fd.angleAxis) << ",\n";
        os << "      \"translationNorm\": " << translationNorm(fd.translation) << ",\n";
        os << "      \"angleAxis\": [" << fd.angleAxis.x << ", " << fd.angleAxis.y << ", "
           << fd.angleAxis.z << "],\n";
        os << "      \"translation\": [" << fd.translation.x << ", " << fd.translation.y << ", "
           << fd.translation.z << "]\n";
        os << "    }";
        if (i + 1 < result.frameDiagnostics.size()) {
            os << ",";
        }
        os << "\n";
    }
    os << "  ],\n";
    os << "  \"stageTimingsMs\": {\n";
    {
        bool first = true;
        for (const auto &[k, v] : report.stageMs) {
            if (!first) {
                os << ",\n";
            }
            first = false;
            os << "    \"" << escapeJsonString(k) << "\": " << v;
        }
    }
    os << "\n  },\n";
    os << "  \"outputs\": {\n";
    os << "    \"eepromBytesWritten\": " << eepromBytesWritten;
    if (eepromCrc32.has_value()) {
        os << ",\n";
        os << "    \"eepromCrc32\": " << *eepromCrc32;
    }
    os << "\n  }\n";
    os << "}\n";
    return os.str();
}

calib::core::ParameterBlock makeInitialParameters(const calib::core::ICameraModel &model,
                                                  int initialWidth, int initialHeight) {
    return makeInitialParameters(model, initialWidth, initialHeight, std::nullopt);
}

calib::core::ParameterBlock
makeInitialParameters(const calib::core::ICameraModel &model, int initialWidth, int initialHeight,
                      std::optional<std::size_t> forwardDistortionTermCount) {
    const double initialFocal = std::max(initialWidth, initialHeight) * 0.9;
    const auto schema = model.schema();
    std::size_t forwardCount = schema.forwardCoefficientNames.size();
    std::size_t backwardCount = schema.backwardCoefficientNames.size();
    if (forwardDistortionTermCount.has_value()) {
        forwardCount = std::clamp(*forwardDistortionTermCount, std::size_t{1}, std::size_t{32});
        backwardCount = forwardCount;
    }

    calib::core::ParameterBlock initial{};
    initial.cameraModelId = model.id();
    initial.intrinsics = {.fx = initialFocal,
                          .fy = initialFocal,
                          .cx = static_cast<double>(initialWidth) * 0.5,
                          .cy = static_cast<double>(initialHeight) * 0.5,
                          .skew = 0.0};
    initial.forwardDistortion = {.name = schema.modelId + "_forward",
                                 .coefficients = std::vector<double>(forwardCount, 0.0)};
    initial.backwardUndistortion = {.name = schema.modelId + "_backward",
                                    .coefficients = std::vector<double>(backwardCount, 0.0)};
    return initial;
}

namespace {

void readJsonDouble(const cv::FileNode &map, const char *key, double &dst) {
    const cv::FileNode n = map[key];
    if (!n.empty()) {
        dst = n.isReal() ? static_cast<double>(n.real()) : static_cast<double>(static_cast<int>(n));
    }
}

void readJsonCoeffSeq(const cv::FileNode &seq, std::vector<double> &out) {
    out.clear();
    if (!seq.isSeq()) {
        return;
    }
    for (const auto &item : seq) {
        if (item.isReal() || item.isInt()) {
            out.push_back(item.isReal() ? static_cast<double>(item.real())
                                        : static_cast<double>(static_cast<int>(item)));
        }
    }
}

} // namespace

bool loadParameterBlockFromCalibrationResultJson(const std::string &path,
                                                 calib::core::ParameterBlock &out,
                                                 std::string *errorMessage) {
    cv::FileStorage fs{};
    try {
        fs.open(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    } catch (const std::exception &ex) {
        if (errorMessage != nullptr) {
            *errorMessage = ex.what();
        }
        return false;
    } catch (...) {
        if (errorMessage != nullptr) {
            *errorMessage = "failed to open calibration JSON";
        }
        return false;
    }
    if (!fs.isOpened()) {
        if (errorMessage != nullptr) {
            *errorMessage = "failed to open calibration JSON";
        }
        return false;
    }
    const cv::FileNode root = fs.root();
    std::string modelId{};
    const cv::FileNode mid = root["intrinsicModelId"];
    if (!mid.empty()) {
        modelId = static_cast<std::string>(mid);
    }
    if (modelId.empty()) {
        if (errorMessage != nullptr) {
            *errorMessage = "missing intrinsicModelId in JSON";
        }
        return false;
    }
    const cv::FileNode intr = root["intrinsics"];
    if (!intr.isMap()) {
        if (errorMessage != nullptr) {
            *errorMessage = "missing intrinsics map in JSON";
        }
        return false;
    }
    calib::core::ParameterBlock pb{};
    pb.cameraModelId = modelId;
    readJsonDouble(intr, "fx", pb.intrinsics.fx);
    readJsonDouble(intr, "fy", pb.intrinsics.fy);
    readJsonDouble(intr, "cx", pb.intrinsics.cx);
    readJsonDouble(intr, "cy", pb.intrinsics.cy);
    readJsonDouble(intr, "skew", pb.intrinsics.skew);
    readJsonCoeffSeq(root["forwardDistortion"], pb.forwardDistortion.coefficients);
    readJsonCoeffSeq(root["backwardUndistortion"], pb.backwardUndistortion.coefficients);
    pb.forwardDistortion.name = "loaded_forward";
    pb.backwardUndistortion.name = "loaded_backward";
    out = std::move(pb);
    return true;
}

bool parameterBlockMatchesCameraModel(const calib::core::ParameterBlock &pb,
                                      const calib::core::ICameraModel &model,
                                      std::string *errorMessage) {
    if (pb.cameraModelId != model.id()) {
        if (errorMessage != nullptr) {
            *errorMessage = "JSON intrinsicModelId '" + pb.cameraModelId +
                            "' does not match camera model '" + model.id() + "'";
        }
        return false;
    }
    const auto schema = model.schema();
    if (pb.forwardDistortion.coefficients.size() != schema.forwardCoefficientNames.size()) {
        if (errorMessage != nullptr) {
            *errorMessage = "forwardDistortion length " +
                            std::to_string(pb.forwardDistortion.coefficients.size()) +
                            " != model forward coefficient count " +
                            std::to_string(schema.forwardCoefficientNames.size());
        }
        return false;
    }
    if (pb.backwardUndistortion.coefficients.size() != schema.backwardCoefficientNames.size()) {
        if (errorMessage != nullptr) {
            *errorMessage = "backwardUndistortion length " +
                            std::to_string(pb.backwardUndistortion.coefficients.size()) +
                            " != model backward coefficient count " +
                            std::to_string(schema.backwardCoefficientNames.size());
        }
        return false;
    }
    return true;
}

void remapAprilTagGeometry(std::vector<calib::core::FrameObservations> &frames, float tagSizeMeters,
                           float tagSpacingMeters, int layoutColumns) {
    std::unordered_set<int> uniqueTagIds{};
    for (const auto &frame : frames) {
        for (const auto &kp : frame.keypoints) {
            if (kp.pointId >= 0) {
                uniqueTagIds.insert(kp.pointId / 4);
            }
        }
    }
    if (uniqueTagIds.empty()) {
        return;
    }

    std::vector<int> tagIds(uniqueTagIds.begin(), uniqueTagIds.end());
    std::sort(tagIds.begin(), tagIds.end());
    std::unordered_map<int, int> idToCompact{};
    idToCompact.reserve(tagIds.size());
    for (std::size_t i = 0; i < tagIds.size(); ++i) {
        idToCompact[tagIds[i]] = static_cast<int>(i);
    }

    int cols = layoutColumns;
    if (cols <= 0 || cols > static_cast<int>(tagIds.size())) {
        cols = std::max(
            1, static_cast<int>(std::lround(std::sqrt(static_cast<double>(tagIds.size())))));
    }
    const double stride = static_cast<double>(tagSizeMeters + tagSpacingMeters);

    for (auto &frame : frames) {
        for (auto &kp : frame.keypoints) {
            const int oldTagId = kp.pointId / 4;
            const int corner = kp.pointId % 4;
            auto it = idToCompact.find(oldTagId);
            if (it == idToCompact.end()) {
                continue;
            }
            const int compactId = it->second;
            const int gridRow = compactId / cols;
            const int gridCol = compactId % cols;
            const double baseX = static_cast<double>(gridCol) * stride;
            const double baseY = static_cast<double>(gridRow) * stride;
            kp.pointId = compactId * 4 + corner;
            kp.pointInTarget.z = 0.0;
            switch (corner) {
            case 0:
                kp.pointInTarget.x = baseX;
                kp.pointInTarget.y = baseY;
                break;
            case 1:
                kp.pointInTarget.x = baseX + static_cast<double>(tagSizeMeters);
                kp.pointInTarget.y = baseY;
                break;
            case 2:
                kp.pointInTarget.x = baseX + static_cast<double>(tagSizeMeters);
                kp.pointInTarget.y = baseY + static_cast<double>(tagSizeMeters);
                break;
            default:
                kp.pointInTarget.x = baseX;
                kp.pointInTarget.y = baseY + static_cast<double>(tagSizeMeters);
                break;
            }
        }
    }
}

std::size_t countUniqueAprilTags(const std::vector<calib::core::FrameObservations> &frames) {
    std::unordered_set<int> ids{};
    for (const auto &frame : frames) {
        for (const auto &kp : frame.keypoints) {
            if (kp.pointId >= 0) {
                ids.insert(kp.pointId / 4);
            }
        }
    }
    return ids.size();
}

bool validateCalibrationRunConfig(const calib::core::CalibrationRunConfig &options,
                                  std::ostream &err) {
    std::string coreErr{};
    if (!calib::core::validateCalibrationRunConfig(options, &coreErr)) {
        err << coreErr << "\n";
        return false;
    }
    if (!options.imageInputKind.empty() && options.imageInputKind != "directory" &&
        options.imageInputKind != "file") {
        err << "paths.image_input must be 'directory', 'file', or empty (auto)\n";
        return false;
    }
    if (options.solver.ceres.functionTolerance <= 0.0 ||
        options.solver.ceres.gradientTolerance <= 0.0 ||
        options.solver.ceres.parameterTolerance <= 0.0) {
        err << "Ceres tolerances (function/gradient/parameter) must be > 0\n";
        return false;
    }
    if (options.solver.ceres.numThreads < 0) {
        err << "solver.ceres_num_threads must be >= 0 (0 = use hardware concurrency)\n";
        return false;
    }
    if (options.mode != "single" && options.mode != "compare-all" &&
        options.mode != "validate-intrinsics") {
        err << "mode must be one of: single, compare-all, validate-intrinsics\n";
        return false;
    }
    // validate-intrinsics: core::validateCalibrationRunConfig (above) requires
    // paths.reference_calibration_json (or legacy root reference_calibration_json) to be
    // non-empty and to point to an existing regular file before load.
    auto contains = [](const std::vector<std::string> &ids, const std::string &id) {
        return std::find(ids.begin(), ids.end(), id) != ids.end();
    };
    if (!contains(calib::core::availableTargetIds(), options.targetId)) {
        err << "Invalid target id '" << options.targetId << "'\n";
        return false;
    }
    if ((options.mode == "single" || options.mode == "validate-intrinsics") &&
        !contains(calib::core::availableCameraModelIds(), options.cameraModelId)) {
        err << "Invalid camera model id '" << options.cameraModelId << "'\n";
        return false;
    }
    if (!contains(calib::core::availableSolverIds(), options.solverId)) {
        err << "Invalid solver id '" << options.solverId << "'\n";
        return false;
    }
    if (!contains(calib::core::availableEepromLayoutIds(), options.eepromLayoutId)) {
        err << "Invalid eeprom layout id '" << options.eepromLayoutId << "'\n";
        return false;
    }
    return true;
}

namespace {

void printCoeffLine(std::ostream &os, const char *label, const std::vector<double> &c) {
    os << "  " << label << ": [";
    for (std::size_t i = 0; i < c.size(); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << c[i];
    }
    os << "]\n";
}

} // namespace

void printCalibrationReportFull(
    const CalibrationRunReport &report, const calib::core::CalibrationResult &result,
    const calib::core::ICameraModel *modelForSchema,
    const calib::core::ReprojectionErrorDistribution *dist,
    const calib::core::RectilinearFovDegrees *fovDeg, const std::string &fovNote,
    const calib::core::SolverOptions &solverOpts, const std::size_t frameCountLoaded,
    const std::optional<std::uint32_t> &eepromCrc32, const std::size_t eepromBytesWritten) {
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== Calibration report ===\n";
    std::cout << "Application version: " << report.applicationVersion << "\n";
    if (!report.gitCommitHash.empty()) {
        std::cout << "Git commit: " << report.gitCommitHash << "\n";
    }
    std::cout << "Wall clock start (UTC): " << formatUtcIsoUtc(report.wallStart) << "\n";
    std::cout << "Wall clock end (UTC):   " << formatUtcIsoUtc(report.wallEnd) << "\n";
    const auto wallMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(report.wallEnd - report.wallStart)
            .count();
    std::cout << "Elapsed wall time: " << wallMs << " ms\n";

    if (report.cfg != nullptr) {
        const auto &cfg = *report.cfg;
        std::cout << "\n--- Run configuration ---\n";
        if (!cfg.loadedFromPath.empty()) {
            std::cout << "Config file: " << cfg.loadedFromPath << "\n";
        }
        std::cout << "Mode: " << cfg.mode << "\n";
        std::cout << "Target: " << cfg.targetId << "\n";
        std::cout << "Camera model (configured): " << cfg.cameraModelId << "\n";
        std::cout << "Solver: " << cfg.solverId << "\n";
        std::cout << "EEPROM layout: " << cfg.eepromLayoutId << "\n";
        if (report.compareAllBestModelId.has_value()) {
            std::cout << "Compare-all selected model: " << *report.compareAllBestModelId << "\n";
        }
        std::cout << "Pipeline: detection_timeout_ms=" << cfg.pipeline.detectionTimeoutMs
                  << " parallel_detections=" << (cfg.pipeline.parallelDetections ? "yes" : "no")
                  << " detect_workers=" << cfg.pipeline.detectWorkers << "\n";
        std::cout << "Frame quality: min_laplacian_var="
                  << cfg.pipeline.frameQuality.minLaplacianVariance
                  << " min_mean_luma=" << cfg.pipeline.frameQuality.minMeanLuma
                  << " max_mean_luma=" << cfg.pipeline.frameQuality.maxMeanLuma
                  << " clahe=" << (cfg.pipeline.frameQuality.claheEnabled ? "on" : "off") << "\n";
        std::cout << "Checkerboard gates: max_quad_angle_dev_deg="
                  << cfg.pipeline.checkerboard.maxQuadAngleDeviationDeg
                  << " max_side_ratio=" << cfg.pipeline.checkerboard.maxSideLengthRatio
                  << " max_homography_rms_px=" << cfg.pipeline.checkerboard.maxHomographyRmsPx
                  << "\n";
    }

    std::cout << "\n--- Input ---\n";
    std::cout << report.inputDescription << "\n";
    std::cout << "Frames loaded: " << frameCountLoaded << "\n";
    std::cout << "Image size: " << report.imageWidth << " x " << report.imageHeight;
    if (report.imageSizeMixed) {
        std::cout << " (mixed sizes across frames)";
    }
    std::cout << "\n";

    std::cout << "\n--- Detection ---\n";
    std::cout << "Valid: " << (report.detectionQuality.valid ? "yes" : "no") << "\n";
    std::cout << "Score: " << report.detectionQuality.score << "\n";
    std::cout << "Reason: " << report.detectionQuality.reason << "\n";
    std::cout << "Recommended min frames: " << report.captureRequirements.minFrames << "\n";
    if (report.apriltagLayoutColumnsUsed > 0) {
        std::cout << "AprilTag layout columns used: " << report.apriltagLayoutColumnsUsed << "\n";
        std::cout << "Unique AprilTag count: " << report.uniqueAprilTagCount << "\n";
    }

    std::cout << "\n--- Intrinsic model (solved) ---\n";
    std::cout << "cameraModelId: " << result.parameters.cameraModelId << "\n";
    const double w = static_cast<double>(report.imageWidth);
    const double h = static_cast<double>(report.imageHeight);
    std::cout << "Principal point offset from center (px): "
              << (result.parameters.intrinsics.cx - 0.5 * (w - 1.0)) << ", "
              << (result.parameters.intrinsics.cy - 0.5 * (h - 1.0)) << "\n";
    std::cout << "fx, fy, cx, cy, skew: " << result.parameters.intrinsics.fx << ", "
              << result.parameters.intrinsics.fy << ", " << result.parameters.intrinsics.cx << ", "
              << result.parameters.intrinsics.cy << ", " << result.parameters.intrinsics.skew
              << "\n";
    std::cout << "fx/fy: "
              << (result.parameters.intrinsics.fy > 1e-12
                      ? result.parameters.intrinsics.fx / result.parameters.intrinsics.fy
                      : 0.0)
              << "\n";
    std::cout << "Effective focal length (px): "
              << (0.5 * (result.parameters.intrinsics.fx + result.parameters.intrinsics.fy))
              << "\n";

    if (fovDeg != nullptr) {
        std::cout << "\n--- Field of view (rectilinear estimate) ---\n";
        if (fovDeg->applicable) {
            std::cout << "Horizontal (deg): " << fovDeg->horizontal << "\n";
            std::cout << "Vertical (deg):   " << fovDeg->vertical << "\n";
            std::cout << "Diagonal (deg):   " << fovDeg->diagonal << "\n";
        } else {
            std::cout << "Not applicable for this camera model (use model-specific tooling).\n";
        }
        if (!fovNote.empty()) {
            std::cout << "Note: " << fovNote << "\n";
        }
    }

    std::cout << "\n--- Reprojection errors (solver aggregate) ---\n";
    std::cout << "RMS (px): " << result.quality.rmsReprojectionError << "\n";
    std::cout << "Max (px): " << result.quality.maxReprojectionError << "\n";

    if (solverOpts.computeIntrinsicCovariance) {
        std::cout << "\n--- Intrinsic uncertainty (marginal std dev, Ceres covariance) ---\n";
        if (result.intrinsicUncertainty.valid) {
            std::cout << "fx, fy, cx, cy, skew (1-sigma): " << result.intrinsicUncertainty.fxStdDev
                      << ", " << result.intrinsicUncertainty.fyStdDev << ", "
                      << result.intrinsicUncertainty.cxStdDev << ", "
                      << result.intrinsicUncertainty.cyStdDev << ", "
                      << result.intrinsicUncertainty.skewStdDev << "\n";
            std::cout << "intrinsicsStdDevSpreadRatio: "
                      << result.intrinsicUncertainty.intrinsicsStdDevSpreadRatio << "\n";
            if (!result.intrinsicUncertainty.forwardDistortionStdDev.empty()) {
                std::cout << "forwardDistortion std dev (per coeff): ";
                for (std::size_t i = 0;
                     i < result.intrinsicUncertainty.forwardDistortionStdDev.size(); ++i) {
                    if (i > 0) {
                        std::cout << ", ";
                    }
                    std::cout << result.intrinsicUncertainty.forwardDistortionStdDev[i];
                }
                std::cout << "\n";
            }
        } else {
            std::cout << "Not available: " << result.intrinsicUncertainty.failureReason << "\n";
        }
    }

    if (dist != nullptr && dist->valid) {
        std::cout << "\n--- Reprojection residuals (post-solve, all points) ---\n";
        std::cout << "Definition: Euclidean |projected - observed| in pixels\n";
        std::cout << "Total points: " << dist->totalPoints << "  Frames: " << dist->frameCount
                  << "\n";
        std::cout << "RMS (px): " << dist->rmsPx << "\n";
        std::cout << "Mean abs (MAE, px): " << dist->meanAbsPx << "\n";
        std::cout << "Median abs (px): " << dist->medianAbsPx << "\n";
        std::cout << "Std dev abs (px): " << dist->stdDevAbsPx << "\n";
        std::cout << "Min / Max abs (px): " << dist->minAbsPx << " / " << dist->maxAbsPx << "\n";
        std::cout << "p90 / p95 / p99 abs (px): " << dist->p90AbsPx << " / " << dist->p95AbsPx
                  << " / " << dist->p99AbsPx << "\n";
    }

    std::cout << "\n--- Solver ---\n";
    std::cout << "Converged: " << (result.converged ? "yes" : "no") << "\n";
    std::cout << "Summary: " << result.solverSummary << "\n";
    std::cout << "Options: max_iterations=" << solverOpts.maxIterations
              << " robust_loss=" << (solverOpts.useRobustLoss ? "on" : "off")
              << " outlier_rejection=" << (solverOpts.enableOutlierRejection ? "on" : "off")
              << " outlier_percentile=" << solverOpts.outlierPercentile << "\n";

    std::cout << "\n--- Distortion coefficients ---\n";
    if (modelForSchema != nullptr) {
        const auto schema = modelForSchema->schema();
        const auto &fwd = result.parameters.forwardDistortion.coefficients;
        const auto &bwd = result.parameters.backwardUndistortion.coefficients;
        for (std::size_t i = 0; i < fwd.size() && i < schema.forwardCoefficientNames.size(); ++i) {
            std::cout << "  forward " << schema.forwardCoefficientNames[i] << ": " << fwd[i]
                      << "\n";
        }
        for (std::size_t i = schema.forwardCoefficientNames.size(); i < fwd.size(); ++i) {
            std::cout << "  forward coeff[" << i << "]: " << fwd[i] << "\n";
        }
        for (std::size_t i = 0; i < bwd.size() && i < schema.backwardCoefficientNames.size(); ++i) {
            std::cout << "  backward " << schema.backwardCoefficientNames[i] << ": " << bwd[i]
                      << "\n";
        }
        for (std::size_t i = schema.backwardCoefficientNames.size(); i < bwd.size(); ++i) {
            std::cout << "  backward coeff[" << i << "]: " << bwd[i] << "\n";
        }
    } else {
        printCoeffLine(std::cout, "forward", result.parameters.forwardDistortion.coefficients);
        printCoeffLine(std::cout, "backward", result.parameters.backwardUndistortion.coefficients);
    }
    std::cout << "Forward L2 norm: "
              << distortionL2Norm(result.parameters.forwardDistortion.coefficients) << "\n";

    if (!result.frameDiagnostics.empty()) {
        std::cout << "\n--- Per frame ---\n";
        for (std::size_t i = 0; i < result.frameDiagnostics.size(); ++i) {
            const auto &fd = result.frameDiagnostics[i];
            std::cout << "  " << fd.frameId << ": points=" << fd.pointCount
                      << " rms=" << fd.rmsReprojectionError << " max=" << fd.maxReprojectionError;
            if (dist != nullptr && i < dist->perFrameMeanAbsPx.size()) {
                std::cout << " mean_abs=" << dist->perFrameMeanAbsPx[i];
            }
            std::cout << " |rot|=" << angleAxisNormDegrees(fd.angleAxis) << " deg"
                      << " |t|=" << translationNorm(fd.translation) << "\n";
        }
    }

    if (!report.stageMs.empty()) {
        std::cout << "\n--- Stage timings (ms) ---\n";
        for (const auto &[k, v] : report.stageMs) {
            std::cout << "  " << k << ": " << v << "\n";
        }
    }

    std::cout << "\n--- Outputs ---\n";
    std::cout << "EEPROM bytes written: " << eepromBytesWritten;
    if (eepromCrc32.has_value()) {
        std::cout << "  CRC32: 0x" << std::hex << std::uppercase << *eepromCrc32 << std::dec;
    }
    std::cout << "\n";

    std::cout.flush();
}

} // namespace calib::app
