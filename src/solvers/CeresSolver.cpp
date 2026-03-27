/**
 * @file CeresSolver.cpp
 *
 * Builds a Ceres problem with one 5-D intrinsics block, variable-size forward distortion,
 * and per-frame angle-axis + translation. Uses dynamic numeric differentiation for the projection
 * functor. Optional second pass drops high residual points (percentile threshold) and re-solves.
 */
#include "calib/solvers/CeresSolver.hpp"
#include "calib/core/Logging.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <ceres/ceres.h>
#include <ceres/covariance.h>
#include <ceres/dynamic_numeric_diff_cost_function.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include "calib/solvers/CeresSolverOptionsWire.hpp"
#include <ceres/rotation.h>

namespace {

/** Per-frame observations after filtering frames with too few points. */
struct FrameData {
    std::string frameId{};
    std::vector<calib::core::Vec3> objectPoints{};
    std::vector<calib::core::Vec2> imagePoints{};
    int imageWidth{0};
    int imageHeight{0};
};

/** 2-D reprojection residual: world point → camera pose → @ref ProjectionModelAdapter::project. */
struct DynamicReprojectionFunctor {
    DynamicReprojectionFunctor(calib::core::ProjectionModelAdapter projectionModel,
                               calib::core::ParameterBlock baseParameters,
                               std::size_t forwardCoeffCount, calib::core::Vec3 objectPoint,
                               calib::core::Vec2 observedPixel)
        : projectionModel_(std::move(projectionModel)), baseParameters_(std::move(baseParameters)),
          forwardCoeffCount_(forwardCoeffCount), objectPoint_(objectPoint),
          observedPixel_(observedPixel) {}

    bool operator()(double const *const *parameters, double *residuals) const {
        const double *intrinsics = parameters[0];
        const bool hasForwardDistortion = forwardCoeffCount_ > 0U;
        const double *forwardDistortion = hasForwardDistortion ? parameters[1] : nullptr;
        const double *angleAxis = hasForwardDistortion ? parameters[2] : parameters[1];
        const double *translation = hasForwardDistortion ? parameters[3] : parameters[2];
        double p[3] = {objectPoint_.x, objectPoint_.y, objectPoint_.z};
        double pCam[3] = {0.0, 0.0, 0.0};
        ceres::AngleAxisRotatePoint(angleAxis, p, pCam);
        pCam[0] += translation[0];
        pCam[1] += translation[1];
        pCam[2] += translation[2];

        calib::core::ParameterBlock params = baseParameters_;
        params.cameraModelId = projectionModel_.modelId;
        params.intrinsics.fx = intrinsics[0];
        params.intrinsics.fy = intrinsics[1];
        params.intrinsics.cx = intrinsics[2];
        params.intrinsics.cy = intrinsics[3];
        params.intrinsics.skew = intrinsics[4];

        if (hasForwardDistortion) {
            params.forwardDistortion.coefficients.assign(forwardDistortion,
                                                         forwardDistortion + forwardCoeffCount_);
        } else {
            params.forwardDistortion.coefficients.clear();
        }
        const auto projected = projectionModel_.project({pCam[0], pCam[1], pCam[2]}, params);
        residuals[0] = projected.x - observedPixel_.x;
        residuals[1] = projected.y - observedPixel_.y;
        return true;
    }

    static ceres::CostFunction *Create(const calib::core::ProjectionModelAdapter &projectionModel,
                                       const calib::core::ParameterBlock &baseParameters,
                                       std::size_t forwardCoeffCount,
                                       const calib::core::Vec3 &objectPoint,
                                       const calib::core::Vec2 &observedPixel) {
        auto *functor = new DynamicReprojectionFunctor(
            projectionModel, baseParameters, forwardCoeffCount, objectPoint, observedPixel);
        auto *cost = new ceres::DynamicNumericDiffCostFunction<DynamicReprojectionFunctor>(functor);
        cost->AddParameterBlock(5);
        if (forwardCoeffCount > 0U) {
            cost->AddParameterBlock(static_cast<int>(forwardCoeffCount));
        }
        cost->AddParameterBlock(3);
        cost->AddParameterBlock(3);
        cost->SetNumResiduals(2);
        return cost;
    }

    calib::core::ProjectionModelAdapter projectionModel_;
    calib::core::ParameterBlock baseParameters_;
    std::size_t forwardCoeffCount_;
    calib::core::Vec3 objectPoint_;
    calib::core::Vec2 observedPixel_;
};

// --- Small utilities for bounds, outlier thresholding, and pose initialization ---

double clampPositive(double value, double fallback) {
    if (std::isfinite(value) && value > 1e-6) {
        return value;
    }
    return fallback;
}

/** Order-statistic at fraction @p p in [0,1] (mutates @p values). */
double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    p = std::clamp(p, 0.0, 1.0);
    const std::size_t idx = static_cast<std::size_t>(p * static_cast<double>(values.size() - 1));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(idx),
                     values.end());
    return values[idx];
}

/** Median of @p values (sorting copy). */
double medianOf(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    if (n % 2U == 1U) {
        return values[n / 2];
    }
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

/** Rough per-frame translation from 2D–3D extent ratio (initial guess for Ceres extrinsics). */
std::array<double, 3> estimateTranslationInit(const FrameData &frame,
                                              const std::array<double, 5> &intrinsics) {
    if (frame.objectPoints.empty() || frame.imagePoints.empty()) {
        return {0.0, 0.0, 1.0};
    }

    double objMinX = frame.objectPoints[0].x;
    double objMaxX = frame.objectPoints[0].x;
    double objMinY = frame.objectPoints[0].y;
    double objMaxY = frame.objectPoints[0].y;
    double imgMinX = frame.imagePoints[0].x;
    double imgMaxX = frame.imagePoints[0].x;
    double imgMinY = frame.imagePoints[0].y;
    double imgMaxY = frame.imagePoints[0].y;
    double objCx = 0.0;
    double objCy = 0.0;
    double imgCx = 0.0;
    double imgCy = 0.0;

    for (std::size_t i = 0; i < frame.objectPoints.size(); ++i) {
        const auto &op = frame.objectPoints[i];
        const auto &ip = frame.imagePoints[i];
        objMinX = std::min(objMinX, op.x);
        objMaxX = std::max(objMaxX, op.x);
        objMinY = std::min(objMinY, op.y);
        objMaxY = std::max(objMaxY, op.y);
        imgMinX = std::min(imgMinX, ip.x);
        imgMaxX = std::max(imgMaxX, ip.x);
        imgMinY = std::min(imgMinY, ip.y);
        imgMaxY = std::max(imgMaxY, ip.y);
        objCx += op.x;
        objCy += op.y;
        imgCx += ip.x;
        imgCy += ip.y;
    }

    const double n = static_cast<double>(frame.objectPoints.size());
    objCx /= n;
    objCy /= n;
    imgCx /= n;
    imgCy /= n;

    const double objectSpanX = std::max(1e-6, objMaxX - objMinX);
    const double objectSpanY = std::max(1e-6, objMaxY - objMinY);
    const double imageSpanX = std::max(1.0, imgMaxX - imgMinX);
    const double imageSpanY = std::max(1.0, imgMaxY - imgMinY);

    const double tzX = intrinsics[0] * objectSpanX / imageSpanX;
    const double tzY = intrinsics[1] * objectSpanY / imageSpanY;
    const double tz = clampPositive(0.5 * (tzX + tzY), 1.0);

    const double tx = ((imgCx - intrinsics[2]) / clampPositive(intrinsics[0], 1000.0)) * tz - objCx;
    const double ty = ((imgCy - intrinsics[3]) / clampPositive(intrinsics[1], 1000.0)) * tz - objCy;
    return {tx, ty, tz};
}

/**
 * DoE uses rotation-only extrinsics (translation fixed at 0). Initializing angle-axis to zero
 * leaves a poor linearization when rays are tilted; estimate a per-frame rotation that maps
 * normalized target directions to linear pinhole camera rays (skew-aware), matching the render
 * convention rays_cam = R * rays_target.
 */
std::array<double, 3> estimateDoEAngleAxisInit(const FrameData &frame,
                                               const std::array<double, 5> &intrinsics) {
    std::array<double, 3> out{0.0, 0.0, 0.0};
    if (frame.objectPoints.size() < 4U) {
        return out;
    }
    const double fx = intrinsics[0];
    const double fy = intrinsics[1];
    const double cx = intrinsics[2];
    const double cy = intrinsics[3];
    const double skew = intrinsics[4];
    if (!(fx > 1e-9 && fy > 1e-9)) {
        return out;
    }

    double h[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < frame.objectPoints.size(); ++i) {
        const auto &op = frame.objectPoints[i];
        double px = op.x;
        double py = op.y;
        double pz = op.z;
        const double lenP = std::sqrt(px * px + py * py + pz * pz);
        if (lenP < 1e-12) {
            continue;
        }
        px /= lenP;
        py /= lenP;
        pz /= lenP;

        const double u = frame.imagePoints[i].x;
        const double v = frame.imagePoints[i].y;
        const double lensY = (v - cy) / fy;
        const double lensX = (u - cx - skew * lensY) / fx;
        double dx = lensX;
        double dy = lensY;
        double dz = 1.0;
        const double lenD = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (lenD < 1e-12) {
            continue;
        }
        dx /= lenD;
        dy /= lenD;
        dz /= lenD;

        // H += d * p^T (3x3)
        h[0] += dx * px;
        h[1] += dx * py;
        h[2] += dx * pz;
        h[3] += dy * px;
        h[4] += dy * py;
        h[5] += dy * pz;
        h[6] += dz * px;
        h[7] += dz * py;
        h[8] += dz * pz;
    }

    cv::Mat Hm(3, 3, CV_64F, h);
    cv::Mat w{};
    cv::Mat u{};
    cv::Mat vt{};
    cv::SVD::compute(Hm, w, u, vt, cv::SVD::FULL_UV);
    cv::Mat vtAdj = vt.clone();
    cv::Mat rMat = u * vtAdj;
    if (cv::determinant(rMat) < 0.0) {
        vtAdj.row(2) *= -1.0;
        rMat = u * vtAdj;
    }
    cv::Vec3d rvec{};
    cv::Rodrigues(rMat, rvec);
    if (!std::isfinite(rvec[0]) || !std::isfinite(rvec[1]) || !std::isfinite(rvec[2])) {
        return {0.0, 0.0, 0.0};
    }
    out = {rvec[0], rvec[1], rvec[2]};
    return out;
}

/** Default --max-abs-distortion (2) matches low-order radial k-style coeffs; radial_poly_cam uses
 *  polynomial θ→ρ terms that often need larger magnitude before saturating the bound. */
double effectiveMaxAbsDistortionCoeff(const std::string &modelId,
                                      const calib::core::SolverOptions &options) {
    if (modelId == "radial_poly_cam") {
        return std::max(options.maxAbsDistortionCoeff, 8.0);
    }
    return options.maxAbsDistortionCoeff;
}

/**
 * Linear pinhole fit for DoE: directions in camera (after per-frame @p angleAxes[fi]) map to pixels
 * via OpenCV-style K with skew. Shared intrinsics across frames.
 */
std::array<double, 5> estimateDoEIntrinsicsPinholeLS(
    const std::vector<FrameData> &frames, const std::vector<std::array<double, 3>> &angleAxes,
    const std::array<double, 5> &fallback, const calib::core::SolverOptions &options,
    int imageWidth, int imageHeight) {
    if (frames.size() != angleAxes.size() || frames.empty()) {
        return fallback;
    }
    std::size_t totalPts = 0;
    for (const auto &fr : frames) {
        totalPts += fr.objectPoints.size();
    }
    if (totalPts < 4U) {
        return fallback;
    }
    const int rows = static_cast<int>(2 * totalPts);
    cv::Mat A = cv::Mat::zeros(rows, 5, CV_64F);
    cv::Mat b = cv::Mat::zeros(rows, 1, CV_64F);
    int r = 0;
    for (std::size_t fi = 0; fi < frames.size(); ++fi) {
        const auto &frame = frames[fi];
        const auto &angleAxis = angleAxes[fi];
        const std::size_t n = frame.objectPoints.size();
        for (std::size_t i = 0; i < n; ++i) {
            double p[3] = {frame.objectPoints[i].x, frame.objectPoints[i].y,
                           frame.objectPoints[i].z};
            double pc[3]{};
            ceres::AngleAxisRotatePoint(angleAxis.data(), p, pc);
            const double dz = pc[2];
            if (!(std::abs(dz) > 1e-9)) {
                continue;
            }
            const double ax = pc[0] / dz;
            const double ay = pc[1] / dz;
            A.at<double>(r, 0) = ax;
            A.at<double>(r, 1) = ay;
            A.at<double>(r, 2) = 1.0;
            b.at<double>(r, 0) = frame.imagePoints[i].x;
            ++r;
            A.at<double>(r, 3) = ay;
            A.at<double>(r, 4) = 1.0;
            b.at<double>(r, 0) = frame.imagePoints[i].y;
            ++r;
        }
    }
    if (r < 8) {
        return fallback;
    }
    A = A.rowRange(0, r);
    b = b.rowRange(0, r);
    cv::Mat x{};
    if (!cv::solve(A, b, x, cv::DECOMP_SVD)) {
        return fallback;
    }
    if (x.rows != 5 || x.cols != 1) {
        return fallback;
    }
    // LS unknowns are [fx, skew, cx, fy, cy]; intrinsics block uses [fx, fy, cx, cy, skew].
    const double fx = x.at<double>(0, 0);
    const double skew = x.at<double>(1, 0);
    const double cx = x.at<double>(2, 0);
    const double fy = x.at<double>(3, 0);
    const double cy = x.at<double>(4, 0);
    std::array<double, 5> out{};
    out[0] = std::clamp(fx, std::max(1e-3, options.minFocal), options.maxFocal);
    out[1] = std::clamp(fy, std::max(1e-3, options.minFocal), options.maxFocal);
    out[2] = std::clamp(cx, 0.0, static_cast<double>(imageWidth));
    out[3] = std::clamp(cy, 0.0, static_cast<double>(imageHeight));
    out[4] = std::clamp(skew, -options.maxAbsSkew, options.maxAbsSkew);
    if (!std::isfinite(out[0]) || !std::isfinite(out[1]) || !std::isfinite(out[2]) ||
        !std::isfinite(out[3]) || !std::isfinite(out[4])) {
        return fallback;
    }
    return out;
}

/** Alternate rotation init and pinhole K so focal length is consistent with DoE ray directions. */
void refineDoEInitialization(std::vector<FrameData> &frames,
                             std::vector<std::array<double, 3>> &angleAxes,
                             std::array<double, 5> &intrinsics,
                             const calib::core::SolverOptions &options, int imageWidth,
                             int imageHeight) {
    constexpr int kIters = 3;
    for (int it = 0; it < kIters; ++it) {
        for (std::size_t fi = 0; fi < frames.size(); ++fi) {
            angleAxes[fi] = estimateDoEAngleAxisInit(frames[fi], intrinsics);
        }
        intrinsics = estimateDoEIntrinsicsPinholeLS(frames, angleAxes, intrinsics, options,
                                                    imageWidth, imageHeight);
    }
}

/**
 * Marginal covariance of intrinsic (+ optional forward distortion) blocks after the last Ceres
 * solve. Uses Ceres' Gauss–Newton covariance approximation; see README for interpretation.
 */
void tryComputeIntrinsicUncertainty(ceres::Problem &problem, std::array<double, 5> &intrinsics,
                                    std::vector<double> &forwardDistortion,
                                    calib::core::IntrinsicUncertaintyDiagnostics &out) {
    out = {};
    ceres::Covariance::Options cov_options;
    ceres::Covariance covariance(cov_options);
    std::vector<std::pair<const double *, const double *>> blocks;
    blocks.emplace_back(intrinsics.data(), intrinsics.data());
    const std::size_t k = forwardDistortion.size();
    if (k > 0U) {
        blocks.emplace_back(forwardDistortion.data(), forwardDistortion.data());
    }
    if (!covariance.Compute(blocks, &problem)) {
        out.failureReason =
            "ceres::Covariance::Compute failed (singular or near-singular information; gauge "
            "ambiguity)";
        return;
    }
    double cov5[5 * 5];
    covariance.GetCovarianceBlock(intrinsics.data(), intrinsics.data(), cov5);
    auto rowStd = [&](int i) { return std::sqrt(std::max(0.0, cov5[i * 5 + i])); };
    out.fxStdDev = rowStd(0);
    out.fyStdDev = rowStd(1);
    out.cxStdDev = rowStd(2);
    out.cyStdDev = rowStd(3);
    out.skewStdDev = rowStd(4);
    double minSe = std::numeric_limits<double>::infinity();
    double maxSe = 0.0;
    for (int i = 0; i < 5; ++i) {
        const double s = rowStd(i);
        if (std::isfinite(s) && s > 0.0) {
            minSe = std::min(minSe, s);
        }
        if (std::isfinite(s)) {
            maxSe = std::max(maxSe, s);
        }
    }
    if (std::isfinite(minSe) && minSe > 0.0 && maxSe > 0.0) {
        out.intrinsicsStdDevSpreadRatio = maxSe / minSe;
    }
    out.forwardDistortionStdDev.clear();
    out.forwardDistortionStdDev.reserve(k);
    if (k > 0U) {
        std::vector<double> covd(k * k);
        covariance.GetCovarianceBlock(forwardDistortion.data(), forwardDistortion.data(),
                                      covd.data());
        for (std::size_t i = 0; i < k; ++i) {
            out.forwardDistortionStdDev.push_back(std::sqrt(std::max(0.0, covd[i * k + i])));
        }
    }
    out.valid = true;
}

} // namespace

namespace calib::solvers {

// --- CeresSolver::solve ---

const char *CeresSolver::id() const {
    return "ceres";
}

core::CalibrationResult CeresSolver::solve(const core::CalibrationProblem &problem,
                                           const core::ProjectionModelAdapter &projectionModel,
                                           const core::SolverOptions &options) const {
    core::log(core::LogLevel::Debug, "solver.ceres: stage=begin");
    core::CalibrationResult result{};
    result.parameters = problem.initialParameters;
    result.parameters.cameraModelId = projectionModel.modelId;
    if (!projectionModel.project) {
        core::log(core::LogLevel::Error, "solver.ceres: projection callback missing");
        result.converged = false;
        result.solverSummary = "Projection model callback is not set";
        return result;
    }

    std::vector<FrameData> frames{};
    frames.reserve(problem.observations.frames.size());
    int imageWidth = 0;
    int imageHeight = 0;
    for (const auto &frame : problem.observations.frames) {
        if (frame.keypoints.size() < 4) {
            continue;
        }
        FrameData data{};
        data.frameId = frame.frameId;
        data.objectPoints.reserve(frame.keypoints.size());
        data.imagePoints.reserve(frame.keypoints.size());
        data.imageWidth = frame.imageWidth;
        data.imageHeight = frame.imageHeight;
        for (const auto &kp : frame.keypoints) {
            data.objectPoints.push_back(kp.pointInTarget);
            data.imagePoints.push_back(kp.pixel);
        }
        frames.push_back(std::move(data));
        if (imageWidth == 0 && imageHeight == 0 && frame.imageWidth > 0 && frame.imageHeight > 0) {
            imageWidth = frame.imageWidth;
            imageHeight = frame.imageHeight;
        }
    }
    core::log(
        core::LogLevel::Debug,
        "solver.ceres: stage=assemble_observations usable_frames=" + std::to_string(frames.size()) +
            " image_size=" + std::to_string(imageWidth) + "x" + std::to_string(imageHeight));

    const bool isDoETarget = problem.observations.targetType == "doe";
    const double distCoeffBound = effectiveMaxAbsDistortionCoeff(projectionModel.modelId, options);
    const std::size_t minFramesRequired =
        isDoETarget ? 1U : (options.fixIntrinsicsAndDistortion ? 1U : 2U);
    if (frames.size() < minFramesRequired || imageWidth <= 0 || imageHeight <= 0) {
        core::log(core::LogLevel::Warn, "solver.ceres: insufficient observations");
        result.converged = false;
        result.solverSummary = "Insufficient observations for calibration";
        return result;
    }

    ceres::Solver::Summary summary{};
    int frameRound = 0;
    while (true) {
        if (frames.size() < minFramesRequired) {
            core::log(core::LogLevel::Warn, "solver.ceres: insufficient frames after drop");
            result.converged = false;
            result.solverSummary = "Insufficient frames after frame outlier rejection";
            return result;
        }

        std::array<double, 5> intrinsics{
            result.parameters.intrinsics.fx,   result.parameters.intrinsics.fy,
            result.parameters.intrinsics.cx,   result.parameters.intrinsics.cy,
            result.parameters.intrinsics.skew,
        };
        intrinsics[0] = clampPositive(intrinsics[0], static_cast<double>(imageWidth));
        intrinsics[1] = clampPositive(intrinsics[1], static_cast<double>(imageWidth));
        const bool principalPointInvalid = !std::isfinite(intrinsics[2]) ||
                                           !std::isfinite(intrinsics[3]) || intrinsics[2] <= 0.0 ||
                                           intrinsics[3] <= 0.0 ||
                                           intrinsics[2] >= static_cast<double>(imageWidth) ||
                                           intrinsics[3] >= static_cast<double>(imageHeight);
        if (principalPointInvalid) {
            intrinsics[2] = static_cast<double>(imageWidth) * 0.5;
            intrinsics[3] = static_cast<double>(imageHeight) * 0.5;
        }

        const std::size_t ncoeffs = result.parameters.forwardDistortion.coefficients.size();
        std::vector<double> forwardDistortion(ncoeffs, 0.0);
        for (std::size_t i = 0;
             i < std::min(ncoeffs, result.parameters.forwardDistortion.coefficients.size()); ++i) {
            forwardDistortion[i] = result.parameters.forwardDistortion.coefficients[i];
        }
        if (isDoETarget && projectionModel.modelId == "radial_poly_cam") {
            // Identity θ→ρ (a1=1, rest 0) matches mild GT; all-zero coeffs force ρ≡0 and a bad
            // basin.
            if (!forwardDistortion.empty()) {
                forwardDistortion[0] = 1.0;
                for (std::size_t i = 1; i < forwardDistortion.size(); ++i) {
                    forwardDistortion[i] = 0.0;
                }
            }
        }

        std::vector<std::array<double, 3>> angleAxes(frames.size(), {0.0, 0.0, 0.0});
        if (isDoETarget) {
            refineDoEInitialization(frames, angleAxes, intrinsics, options, imageWidth,
                                    imageHeight);
        }
        std::vector<std::array<double, 3>> translations{};
        translations.reserve(frames.size());
        for (const auto &frame : frames) {
            translations.push_back(estimateTranslationInit(frame, intrinsics));
        }

        ceres::Problem ceresProblem{};
        ceres::Problem refinedProblem{};
        std::size_t refinedResidualCount = 0;
        // Problem owns the loss function pointer after AddResidualBlock.
        // DoE (single-frame, many co-linear rays): Huber loss often inflates RMS on near-Gaussian
        // spot noise; use plain L2 unless the user explicitly needs robust down-weighting.
        ceres::LossFunction *loss = nullptr;
        if (!isDoETarget && options.useRobustLoss) {
            loss = new ceres::HuberLoss(options.robustLossScale);
        }

        for (std::size_t fi = 0; fi < frames.size(); ++fi) {
            const auto &frame = frames[fi];
            for (std::size_t pi = 0; pi < frame.objectPoints.size(); ++pi) {
                ceres::CostFunction *cost = DynamicReprojectionFunctor::Create(
                    projectionModel, result.parameters, forwardDistortion.size(),
                    frame.objectPoints[pi], frame.imagePoints[pi]);
                std::vector<double *> parameterBlocks{};
                parameterBlocks.reserve(forwardDistortion.empty() ? 3 : 4);
                parameterBlocks.push_back(intrinsics.data());
                if (!forwardDistortion.empty()) {
                    parameterBlocks.push_back(forwardDistortion.data());
                }
                parameterBlocks.push_back(angleAxes[fi].data());
                parameterBlocks.push_back(translations[fi].data());
                ceresProblem.AddResidualBlock(cost, loss, parameterBlocks);
            }
        }
        core::log(core::LogLevel::Debug, "solver.ceres: stage=problem_built");

        // Keep focal lengths and principal point in physical ranges.
        ceresProblem.SetParameterLowerBound(intrinsics.data(), 0, std::max(1e-3, options.minFocal));
        ceresProblem.SetParameterLowerBound(intrinsics.data(), 1, std::max(1e-3, options.minFocal));
        ceresProblem.SetParameterUpperBound(intrinsics.data(), 0, options.maxFocal);
        ceresProblem.SetParameterUpperBound(intrinsics.data(), 1, options.maxFocal);
        ceresProblem.SetParameterLowerBound(intrinsics.data(), 2, 0.0);
        ceresProblem.SetParameterUpperBound(intrinsics.data(), 2, static_cast<double>(imageWidth));
        ceresProblem.SetParameterLowerBound(intrinsics.data(), 3, 0.0);
        ceresProblem.SetParameterUpperBound(intrinsics.data(), 3, static_cast<double>(imageHeight));
        ceresProblem.SetParameterLowerBound(intrinsics.data(), 4, -options.maxAbsSkew);
        ceresProblem.SetParameterUpperBound(intrinsics.data(), 4, options.maxAbsSkew);
        for (std::size_t di = 0; di < forwardDistortion.size(); ++di) {
            ceresProblem.SetParameterLowerBound(forwardDistortion.data(), static_cast<int>(di),
                                                -distCoeffBound);
            ceresProblem.SetParameterUpperBound(forwardDistortion.data(), static_cast<int>(di),
                                                distCoeffBound);
        }
        for (auto &translation : translations) {
            if (isDoETarget) {
                // DoE solve is rotation-only; keep translation fixed.
                translation = {0.0, 0.0, 0.0};
                ceresProblem.SetParameterBlockConstant(translation.data());
            } else {
                ceresProblem.SetParameterLowerBound(translation.data(), 2, 1e-3);
            }
        }
        if (options.fixIntrinsicsAndDistortion) {
            ceresProblem.SetParameterBlockConstant(intrinsics.data());
            if (!forwardDistortion.empty()) {
                ceresProblem.SetParameterBlockConstant(forwardDistortion.data());
            }
            core::log(core::LogLevel::Debug,
                      "solver.ceres: intrinsics and forward distortion fixed");
        }

        ceres::Solver::Options ceresOptions{};
        wireCeresSolverOptions(options, ceresOptions);
        ceres::Solve(ceresOptions, &ceresProblem, &summary);
        core::log(core::LogLevel::Debug, "solver.ceres: stage=optimize_done iters=" +
                                             std::to_string(summary.iterations.size()) +
                                             " final_cost=" + std::to_string(summary.final_cost));

        if (options.enableOutlierRejection) {
            refinedResidualCount = 0;
            std::vector<std::vector<std::size_t>> keptIndices(frames.size());
            for (std::size_t fi = 0; fi < frames.size(); ++fi) {
                std::vector<double> errs{};
                errs.reserve(frames[fi].objectPoints.size());
                for (std::size_t pi = 0; pi < frames[fi].objectPoints.size(); ++pi) {
                    const auto &op = frames[fi].objectPoints[pi];
                    double p[3] = {op.x, op.y, op.z};
                    double pCam[3] = {0.0, 0.0, 0.0};
                    ceres::AngleAxisRotatePoint(angleAxes[fi].data(), p, pCam);
                    pCam[0] += translations[fi][0];
                    pCam[1] += translations[fi][1];
                    pCam[2] += translations[fi][2];
                    core::ParameterBlock tmp = result.parameters;
                    tmp.intrinsics.fx = intrinsics[0];
                    tmp.intrinsics.fy = intrinsics[1];
                    tmp.intrinsics.cx = intrinsics[2];
                    tmp.intrinsics.cy = intrinsics[3];
                    tmp.intrinsics.skew = intrinsics[4];
                    tmp.forwardDistortion.coefficients.assign(forwardDistortion.begin(),
                                                              forwardDistortion.end());
                    const auto projected =
                        projectionModel.project({pCam[0], pCam[1], pCam[2]}, tmp);
                    const auto &obs = frames[fi].imagePoints[pi];
                    const double dx = projected.x - obs.x;
                    const double dy = projected.y - obs.y;
                    errs.push_back(std::sqrt(dx * dx + dy * dy));
                }
                const double pCut = percentile(errs, options.outlierPercentile);
                const double threshold = std::max(options.outlierThresholdFloorPx, pCut);
                for (std::size_t pi = 0; pi < errs.size(); ++pi) {
                    if (errs[pi] <= threshold) {
                        keptIndices[fi].push_back(pi);
                    }
                }
            }

            ceres::LossFunction *refinedLoss = nullptr;
            if (!isDoETarget && options.useRobustLoss) {
                refinedLoss = new ceres::HuberLoss(options.robustLossScale);
            }
            for (std::size_t fi = 0; fi < frames.size(); ++fi) {
                if (keptIndices[fi].size() < 6) {
                    continue;
                }
                for (const auto pi : keptIndices[fi]) {
                    ceres::CostFunction *cost = DynamicReprojectionFunctor::Create(
                        projectionModel, result.parameters, forwardDistortion.size(),
                        frames[fi].objectPoints[pi], frames[fi].imagePoints[pi]);
                    std::vector<double *> parameterBlocks{};
                    parameterBlocks.reserve(forwardDistortion.empty() ? 3 : 4);
                    parameterBlocks.push_back(intrinsics.data());
                    if (!forwardDistortion.empty()) {
                        parameterBlocks.push_back(forwardDistortion.data());
                    }
                    parameterBlocks.push_back(angleAxes[fi].data());
                    parameterBlocks.push_back(translations[fi].data());
                    refinedProblem.AddResidualBlock(cost, refinedLoss, parameterBlocks);
                    ++refinedResidualCount;
                }
            }
            if (refinedResidualCount > 0) {
                if (refinedProblem.HasParameterBlock(intrinsics.data())) {
                    refinedProblem.SetParameterLowerBound(intrinsics.data(), 0,
                                                          std::max(1e-3, options.minFocal));
                    refinedProblem.SetParameterLowerBound(intrinsics.data(), 1,
                                                          std::max(1e-3, options.minFocal));
                    refinedProblem.SetParameterUpperBound(intrinsics.data(), 0, options.maxFocal);
                    refinedProblem.SetParameterUpperBound(intrinsics.data(), 1, options.maxFocal);
                    refinedProblem.SetParameterLowerBound(intrinsics.data(), 4,
                                                          -options.maxAbsSkew);
                    refinedProblem.SetParameterUpperBound(intrinsics.data(), 4, options.maxAbsSkew);
                }
                if (refinedProblem.HasParameterBlock(forwardDistortion.data())) {
                    for (std::size_t di = 0; di < forwardDistortion.size(); ++di) {
                        refinedProblem.SetParameterLowerBound(
                            forwardDistortion.data(), static_cast<int>(di), -distCoeffBound);
                        refinedProblem.SetParameterUpperBound(forwardDistortion.data(),
                                                              static_cast<int>(di), distCoeffBound);
                    }
                }
                for (auto &translation : translations) {
                    if (refinedProblem.HasParameterBlock(translation.data())) {
                        if (isDoETarget) {
                            refinedProblem.SetParameterBlockConstant(translation.data());
                        } else {
                            refinedProblem.SetParameterLowerBound(translation.data(), 2, 1e-3);
                        }
                    }
                }
                if (options.fixIntrinsicsAndDistortion) {
                    if (refinedProblem.HasParameterBlock(intrinsics.data())) {
                        refinedProblem.SetParameterBlockConstant(intrinsics.data());
                    }
                    if (!forwardDistortion.empty() &&
                        refinedProblem.HasParameterBlock(forwardDistortion.data())) {
                        refinedProblem.SetParameterBlockConstant(forwardDistortion.data());
                    }
                }
                ceres::Solve(ceresOptions, &refinedProblem, &summary);
                core::log(core::LogLevel::Debug, "solver.ceres: stage=outlier_refine_done");
            } else {
                core::log(core::LogLevel::Debug, "solver.ceres: stage=outlier_refine_skipped");
            }
        }

        if (options.computeIntrinsicCovariance) {
            if (options.fixIntrinsicsAndDistortion) {
                result.intrinsicUncertainty.valid = false;
                result.intrinsicUncertainty.failureReason =
                    "compute_intrinsic_covariance skipped when intrinsics are fixed (pose-only "
                    "solve)";
            } else {
                ceres::Problem *covProblem = &ceresProblem;
                if (options.enableOutlierRejection && refinedResidualCount > 0) {
                    covProblem = &refinedProblem;
                }
                tryComputeIntrinsicUncertainty(*covProblem, intrinsics, forwardDistortion,
                                               result.intrinsicUncertainty);
            }
        }

        result.parameters.intrinsics.fx = intrinsics[0];
        result.parameters.intrinsics.fy = intrinsics[1];
        result.parameters.intrinsics.cx = intrinsics[2];
        result.parameters.intrinsics.cy = intrinsics[3];
        result.parameters.intrinsics.skew = intrinsics[4];
        if (result.parameters.forwardDistortion.name.empty() ||
            result.parameters.forwardDistortion.name == "none") {
            result.parameters.forwardDistortion.name = "custom";
        }
        result.parameters.forwardDistortion.coefficients.assign(forwardDistortion.begin(),
                                                                forwardDistortion.end());
        if (result.parameters.backwardUndistortion.coefficients.size() ==
            result.parameters.forwardDistortion.coefficients.size()) {
            result.parameters.backwardUndistortion.coefficients =
                result.parameters.forwardDistortion.coefficients;
        }

        {
            const bool canAttemptFrameDrop = options.enableFrameOutlierRejection && !isDoETarget &&
                                             options.frameOutlierRmsMedianMultiplier > 0.0 &&
                                             frameRound + 1 < options.frameOutlierMaxPasses;
            if (canAttemptFrameDrop) {
                std::vector<double> frameRms;
                frameRms.reserve(frames.size());
                for (std::size_t fi = 0; fi < frames.size(); ++fi) {
                    double frameSumSq = 0.0;
                    std::size_t nPt = 0;
                    for (std::size_t pi = 0; pi < frames[fi].objectPoints.size(); ++pi) {
                        const auto &op = frames[fi].objectPoints[pi];
                        double p[3] = {op.x, op.y, op.z};
                        double pCam[3] = {0.0, 0.0, 0.0};
                        ceres::AngleAxisRotatePoint(angleAxes[fi].data(), p, pCam);
                        pCam[0] += translations[fi][0];
                        pCam[1] += translations[fi][1];
                        pCam[2] += translations[fi][2];
                        core::ParameterBlock tmp = result.parameters;
                        tmp.intrinsics.fx = intrinsics[0];
                        tmp.intrinsics.fy = intrinsics[1];
                        tmp.intrinsics.cx = intrinsics[2];
                        tmp.intrinsics.cy = intrinsics[3];
                        tmp.intrinsics.skew = intrinsics[4];
                        tmp.forwardDistortion.coefficients.assign(forwardDistortion.begin(),
                                                                  forwardDistortion.end());
                        const auto projected =
                            projectionModel.project({pCam[0], pCam[1], pCam[2]}, tmp);
                        const auto &obs = frames[fi].imagePoints[pi];
                        const double dx = projected.x - obs.x;
                        const double dy = projected.y - obs.y;
                        frameSumSq += dx * dx + dy * dy;
                        ++nPt;
                    }
                    frameRms.push_back(nPt > 0 ? std::sqrt(frameSumSq / static_cast<double>(nPt))
                                               : 0.0);
                }
                const double med = medianOf(frameRms);
                double threshold = med * options.frameOutlierRmsMedianMultiplier;
                if (options.frameOutlierMinAbsoluteRmsPx > 0.0) {
                    threshold = std::max(threshold, options.frameOutlierMinAbsoluteRmsPx);
                }
                std::vector<FrameData> nextFrames;
                nextFrames.reserve(frames.size());
                for (std::size_t fi = 0; fi < frames.size(); ++fi) {
                    if (frameRms[fi] <= threshold) {
                        nextFrames.push_back(frames[fi]);
                    } else {
                        core::log(core::LogLevel::Warn,
                                  "solver.ceres: frame_outlier_drop id=" + frames[fi].frameId +
                                      " frame_rms=" + std::to_string(frameRms[fi]) +
                                      " threshold=" + std::to_string(threshold) +
                                      " median_frame_rms=" + std::to_string(med));
                    }
                }
                const std::size_t minRem =
                    std::max(minFramesRequired, options.frameOutlierMinRemainingFrames);
                if (nextFrames.size() >= minRem && nextFrames.size() < frames.size()) {
                    frames = std::move(nextFrames);
                    ++frameRound;
                    continue;
                }
            }
        }

        double sumSq = 0.0;
        double maxErr = 0.0;
        std::size_t count = 0;
        result.frameDiagnostics.clear();
        result.frameDiagnostics.reserve(frames.size());
        for (std::size_t fi = 0; fi < frames.size(); ++fi) {
            double frameSumSq = 0.0;
            double frameMaxErr = 0.0;
            std::size_t frameCount = 0;
            for (std::size_t pi = 0; pi < frames[fi].objectPoints.size(); ++pi) {
                const auto &op = frames[fi].objectPoints[pi];
                double p[3] = {op.x, op.y, op.z};
                double pCam[3] = {0.0, 0.0, 0.0};
                ceres::AngleAxisRotatePoint(angleAxes[fi].data(), p, pCam);
                pCam[0] += translations[fi][0];
                pCam[1] += translations[fi][1];
                pCam[2] += translations[fi][2];
                const auto projected =
                    projectionModel.project({pCam[0], pCam[1], pCam[2]}, result.parameters);
                const auto &obs = frames[fi].imagePoints[pi];
                const double dx = projected.x - obs.x;
                const double dy = projected.y - obs.y;
                const double err = std::sqrt(dx * dx + dy * dy);
                sumSq += dx * dx + dy * dy;
                maxErr = std::max(maxErr, err);
                frameSumSq += dx * dx + dy * dy;
                frameMaxErr = std::max(frameMaxErr, err);
                ++frameCount;
                ++count;
            }
            core::FrameDiagnostics fd{};
            fd.frameId = frames[fi].frameId;
            fd.pointCount = frameCount;
            fd.rmsReprojectionError =
                frameCount > 0 ? std::sqrt(frameSumSq / static_cast<double>(frameCount)) : 0.0;
            fd.maxReprojectionError = frameMaxErr;
            fd.angleAxis = {.x = angleAxes[fi][0], .y = angleAxes[fi][1], .z = angleAxes[fi][2]};
            fd.translation = {
                .x = translations[fi][0], .y = translations[fi][1], .z = translations[fi][2]};
            result.frameDiagnostics.push_back(fd);
        }

        result.quality.rmsReprojectionError =
            count > 0 ? std::sqrt(sumSq / static_cast<double>(count)) : 0.0;
        result.quality.maxReprojectionError = maxErr;
        result.converged = summary.termination_type != ceres::FAILURE;

        std::ostringstream ss{};
        ss << "Custom Ceres solve, final cost=" << summary.final_cost
           << ", iterations=" << summary.iterations.size() << ", frames=" << frames.size();
        result.solverSummary = ss.str();
        core::log(core::LogLevel::Debug,
                  "solver.ceres: stage=finalize rms=" +
                      std::to_string(result.quality.rmsReprojectionError) +
                      " max=" + std::to_string(result.quality.maxReprojectionError) +
                      " converged=" + std::string(result.converged ? "true" : "false"));
        return result;
    }
}

} // namespace calib::solvers
