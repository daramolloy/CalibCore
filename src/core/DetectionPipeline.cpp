/**
 * @file DetectionPipeline.cpp
 * @brief @ref calib::core::runParallelTargetDetection and helpers.
 */
#include "calib/core/DetectionPipeline.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>

#include "calib/core/FrameQualityFilter.hpp"
#include "calib/core/Logging.hpp"

#include <opencv2/imgproc.hpp>

namespace calib::core {

std::optional<FrameObservations> detectWithTimeout(const std::shared_ptr<ITargetDetector> &detector,
                                                   const cv::Mat &image, const std::string &frameId,
                                                   int timeoutMs) {
    std::promise<FrameObservations> promise{};
    auto future = promise.get_future();
    auto detectorCopy = detector;
    auto imageCopy = image.clone();
    auto frameIdCopy = frameId;
    std::thread worker([detectorCopy, imageCopy, frameIdCopy, p = std::move(promise)]() mutable {
        p.set_value(detectorCopy->detect(imageCopy, frameIdCopy));
    });

    if (future.wait_for(std::chrono::milliseconds(timeoutMs)) == std::future_status::ready) {
        worker.join();
        return future.get();
    }

    worker.detach();
    return std::nullopt;
}

std::optional<std::string>
runParallelTargetDetection(const std::shared_ptr<ITargetDetector> &detector,
                           const std::vector<std::pair<std::string, cv::Mat>> &frames,
                           const PipelineSettings &pipeline,
                           std::vector<std::optional<FrameObservations>> &outResults) {
    outResults.assign(frames.size(), std::nullopt);

    const std::size_t autoWorkers = std::max(1U, std::thread::hardware_concurrency());
    const std::size_t workerCount =
        pipeline.parallelDetections
            ? static_cast<std::size_t>(pipeline.detectWorkers > 0 ? pipeline.detectWorkers
                                                                  : static_cast<int>(autoWorkers))
            : 1U;

    std::vector<std::shared_ptr<ITargetDetector>> workerDetectors{};
    workerDetectors.reserve(workerCount);
    for (std::size_t w = 0; w < workerCount; ++w) {
        workerDetectors.push_back(detector->cloneForParallelDetection());
    }

    std::atomic<std::size_t> nextIndex{0};
    std::vector<std::thread> workers{};
    workers.reserve(workerCount);

    auto detectTask = [&](const std::shared_ptr<ITargetDetector> &det, std::size_t i) {
        const auto &frameId = frames[i].first;
        const auto &image = frames[i].second;
        cv::Mat feedToDetector = image;
        const bool fqActive = frameQualityPipelineActive(pipeline.frameQuality);
        if (fqActive) {
            cv::Mat gray = toGray8(image);
            const auto q = evaluateFrameQuality(gray, pipeline.frameQuality);
            if (!q.pass) {
                FrameObservations rejected{};
                rejected.frameId = frameId;
                rejected.imageWidth = image.cols;
                rejected.imageHeight = image.rows;
                log(LogLevel::Debug, "stage=frame_quality_skip frame=" + frameId +
                                         " reason=" + q.reason +
                                         " lap_var=" + std::to_string(q.metrics.laplacianVariance) +
                                         " mean_luma=" + std::to_string(q.metrics.meanLuma));
                outResults[i] = std::move(rejected);
                return;
            }
            if (pipeline.frameQuality.claheEnabled) {
                cv::Mat claheGray{};
                applyClaheForDetection(gray, claheGray, pipeline.frameQuality);
                feedToDetector = claheGray;
            }
        }
        auto maybeObs =
            detectWithTimeout(det, feedToDetector, frameId, pipeline.detectionTimeoutMs);
        if (!maybeObs.has_value()) {
            log(LogLevel::Warn, "stage=detection_timeout frame=" + frameId +
                                    " timeout_ms=" + std::to_string(pipeline.detectionTimeoutMs));
        }
        outResults[i] = std::move(maybeObs);
    };

    for (std::size_t w = 0; w < workerCount; ++w) {
        workers.emplace_back([&, w]() {
            const std::shared_ptr<ITargetDetector> &det = workerDetectors[w];
            while (true) {
                const std::size_t i = nextIndex.fetch_add(1);
                if (i >= frames.size()) {
                    break;
                }
                detectTask(det, i);
            }
        });
    }
    for (auto &t : workers) {
        t.join();
    }

    return std::nullopt;
}

void warnIfBelowRecommendedFrameCount(const ITargetDetector &detector, const ObservationSet &obs) {
    std::size_t validFrames = 0;
    for (const auto &frame : obs.frames) {
        if (!frame.keypoints.empty()) {
            ++validFrames;
        }
    }
    const std::size_t minRec = detector.captureRequirements().minFrames;
    if (minRec > 0U && validFrames > 0U && validFrames < minRec) {
        log(LogLevel::Warn,
            "stage=below_recommended_detection_frames valid_frames=" + std::to_string(validFrames) +
                " recommended_min=" + std::to_string(minRec));
    }
}

std::optional<std::string> evaluateDetectionHullImageCoverage(const ObservationSet &observations,
                                                              double minHullAreaRatio) {
    if (!(minHullAreaRatio > 0.0)) {
        return std::nullopt;
    }
    for (const auto &frame : observations.frames) {
        if (frame.keypoints.empty()) {
            continue;
        }
        const int iw = frame.imageWidth;
        const int ih = frame.imageHeight;
        if (iw <= 0 || ih <= 0) {
            return std::string("point_hull_image_area: frame ") + frame.frameId +
                   " has invalid image dimensions for coverage check";
        }
        const double imageArea = static_cast<double>(iw) * static_cast<double>(ih);
        if (frame.keypoints.size() < 3U) {
            std::ostringstream os;
            os << "point_hull_image_area: frame " << frame.frameId << " has "
               << frame.keypoints.size() << " points (need >= 3 for convex hull coverage)";
            return os.str();
        }
        std::vector<cv::Point2f> pts;
        pts.reserve(frame.keypoints.size());
        for (const auto &kp : frame.keypoints) {
            pts.emplace_back(static_cast<float>(kp.pixel.x), static_cast<float>(kp.pixel.y));
        }
        std::vector<cv::Point2f> hull;
        cv::convexHull(pts, hull, true, true);
        const double hullArea = std::abs(cv::contourArea(hull));
        const double ratio = hullArea / imageArea;
        if (ratio + 1e-12 < minHullAreaRatio) {
            std::ostringstream os;
            os << std::fixed << std::setprecision(4) << "point_hull_image_area: frame "
               << frame.frameId << " convex hull area ratio " << ratio << " (minimum "
               << minHullAreaRatio << ")";
            return os.str();
        }
    }
    return std::nullopt;
}

} // namespace calib::core
