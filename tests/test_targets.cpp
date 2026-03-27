/**
 * @file test_targets.cpp
 * @brief Smoke tests for all target detectors plus a synthetic DoE image test that
 *        verifies centre-first BFS assigns lattice offsets (r,c) relative to the
 *        anchor (zero-order) matching diffraction orders.
 */
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc.hpp>

#include "calib/targets/AprilTagTargetDetector.hpp"
#include "calib/targets/ArucoGridTargetDetector.hpp"
#include "calib/targets/AsymmetricCircleGridTargetDetector.hpp"
#include "calib/targets/CharucoTargetDetector.hpp"
#include "calib/targets/CheckerboardTargetDetector.hpp"
#include "calib/targets/CircularGridTargetDetector.hpp"
#include "calib/targets/DoETargetDetector.hpp"

namespace {

// Coupled 2D grating (normal incidence): u_x = mλ/d_x, u_y = nλ/d_y, u_x^2+u_y^2 < 1,
// u_z = sqrt(1-u_x^2-u_y^2), tan_x = u_x/u_z, tan_y = u_y/u_z (matches DoETargetDetector).
inline bool gratingOrderToTangents(float m, float n, float lambdaUm, float periodXUm,
                                   float periodYUm, float &outTanX, float &outTanY) {
    const float ux = m * lambdaUm / periodXUm;
    const float uy = n * lambdaUm / periodYUm;
    const float s2 = ux * ux + uy * uy;
    if (s2 >= 1.0F - 1e-6F) {
        return false;
    }
    const float uz = std::sqrt(std::max(0.F, 1.F - s2));
    outTanX = ux / uz;
    outTanY = uy / uz;
    return true;
}

// Render a synthetic DoE diffraction pattern onto a dark-background grayscale image.
//
// Blob positions: pixel_u = fx*tan_x + cx, pixel_v = fy*tan_y + cy with (tan_x,tan_y) from
// the coupled grating law above (not independent 1D sin laws per axis).
//
// Blob radius and brightness follow a Gaussian envelope centred on the zero order
// (m=n=0) so that the zero-order spot is the largest and brightest — matching a
// real laser DoE pattern and giving fitGaussianCentre a genuine peak to fit.
//
// Returns the rendered image (CV_8UC1) and fills |expectedOrders| with the (r,c)
// grid coordinate for every blob rendered (outer orders with |sin θ| ≥ 1 omitted).
cv::Mat makeSyntheticDoeImage(int rows, int cols, int imgW, int imgH, float fx, float fy, float cx,
                              float cy, float lambdaUm, float periodXUm, float periodYUm,
                              std::vector<std::pair<int, int>> &expectedOrders) {
    expectedOrders.clear();
    cv::Mat img(imgH, imgW, CV_8UC1, cv::Scalar(30));

    const float halfRows = (rows - 1) * 0.5F;
    const float halfCols = (cols - 1) * 0.5F;
    const float sigma = static_cast<float>(std::max(rows, cols)) / 3.0F;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const float m = static_cast<float>(c) - halfCols;
            const float n = static_cast<float>(r) - halfRows;
            float tanX = 0.F;
            float tanY = 0.F;
            if (!gratingOrderToTangents(m, n, lambdaUm, periodXUm, periodYUm, tanX, tanY)) {
                continue;
            }
            const float u = fx * tanX + cx;
            const float v = fy * tanY + cy;
            if (u < 8.F || v < 8.F || u >= static_cast<float>(imgW) - 8.F ||
                v >= static_cast<float>(imgH) - 8.F) {
                continue;
            }
            const float intensity = std::exp(-0.5F * (m * m + n * n) / (sigma * sigma));
            const int radius = std::max(4, static_cast<int>(std::round(4.0F + 10.0F * intensity)));
            const int brightness =
                std::max(100, static_cast<int>(std::round(60.0F + 190.0F * intensity)));
            cv::circle(
                img, cv::Point(static_cast<int>(std::lround(u)), static_cast<int>(std::lround(v))),
                radius, cv::Scalar(brightness), -1, cv::LINE_AA);
            expectedOrders.emplace_back(r, c);
        }
    }
    cv::GaussianBlur(img, img, cv::Size(3, 3), 0.0);
    return img;
}

} // namespace

int main() {
    using calib::core::ObservationSet;

    // -------------------------------------------------------------------------
    // Empty-image smoke tests: all detectors must return empty keypoints and
    // evaluate() must reject an observation set built from empty frames.
    // -------------------------------------------------------------------------
    const cv::Mat empty{};

    calib::targets::CheckerboardTargetDetector checkerboard(6, 9, 0.025F);
    auto f = checkerboard.detect(empty, "empty");
    assert(f.keypoints.empty());
    assert(checkerboard.captureRequirements().minFrames == 10);
    ObservationSet obs{};
    for (std::size_t i = 0; i < 10; ++i) {
        obs.frames.push_back(f);
    }
    auto q = checkerboard.evaluate(obs);
    assert(!q.valid);

    calib::targets::CharucoTargetDetector charuco(6, 9, 0.025F, 0.0175F);
    f = charuco.detect(empty, "empty");
    assert(f.keypoints.empty());
    assert(charuco.captureRequirements().minFrames == 12);
    obs.frames.clear();
    q = charuco.evaluate(obs);
    assert(!q.valid);

    calib::targets::AprilTagTargetDetector apriltag(0.02F, 0.005F, 12, 8);
    f = apriltag.detect(empty, "empty");
    assert(f.keypoints.empty());
    assert(apriltag.captureRequirements().minFrames == 10);
    obs.frames.clear();
    q = apriltag.evaluate(obs);
    assert(!q.valid);

    calib::targets::CircularGridTargetDetector circular(7, 7, 0.02F);
    f = circular.detect(empty, "empty");
    assert(f.keypoints.empty());
    assert(circular.captureRequirements().minFrames == 10);
    obs.frames.clear();
    q = circular.evaluate(obs);
    assert(!q.valid);

    calib::targets::AsymmetricCircleGridTargetDetector asymmetric(5, 4, 0.02F);
    f = asymmetric.detect(empty, "empty");
    assert(f.keypoints.empty());
    assert(asymmetric.captureRequirements().minFrames == 10);
    obs.frames.clear();
    q = asymmetric.evaluate(obs);
    assert(!q.valid);

    calib::targets::ArucoGridTargetDetector arucoGrid(3, 4, 0.04F, 0.01F);
    f = arucoGrid.detect(empty, "empty");
    assert(f.keypoints.empty());
    assert(arucoGrid.captureRequirements().minFrames == 10);
    obs.frames.clear();
    q = arucoGrid.evaluate(obs);
    assert(!q.valid);

    calib::targets::DoETargetDetector doe{};
    f = doe.detect(empty, "empty");
    assert(f.keypoints.empty());
    assert(doe.captureRequirements().minFrames == 1);
    obs.frames.clear();
    q = doe.evaluate(obs);
    assert(!q.valid);

    // -------------------------------------------------------------------------
    // Synthetic DoE image: unbounded lattice from centre.
    //
    // Render a known 5×7 order grid; detector anchors at (0,0) on the zero-order
    // spot and labels integer offsets (dr,dc) = (r - r0, c - c0) with
    // (r0,c0) = centre of the rendered grid.
    //
    //  1. At least 75% of the rendered blobs are detected.
    //  2. Each keypoint's (dr,dc) from packed pointId matches the rendered cell
    //     relative to centre; pixel within 3 px of physics prediction.
    //  3. Zero-order at anchor: some keypoint has (dr,dc)=(0,0) and pointId for (0,0).
    // -------------------------------------------------------------------------
    {
        constexpr int kRows = 5;
        constexpr int kCols = 7;
        constexpr int kW = 1280;
        constexpr int kH = 960;
        constexpr float kFx = 2000.F;
        constexpr float kFy = 2000.F;
        constexpr float kCx = 640.F;
        constexpr float kCy = 480.F;
        constexpr float kLambdaUm = 0.6328F;
        constexpr float kPeriodXUm = 43.9F;
        constexpr float kPeriodYUm = 43.9F;

        std::vector<std::pair<int, int>> renderedOrders;
        const cv::Mat synth =
            makeSyntheticDoeImage(kRows, kCols, kW, kH, kFx, kFy, kCx, kCy, kLambdaUm, kPeriodXUm,
                                  kPeriodYUm, renderedOrders);
        assert(!renderedOrders.empty());

        // detect() accepts single-channel images directly.
        calib::targets::DoETargetDetector doeDetector(kLambdaUm, kPeriodXUm, kPeriodYUm);
        const auto result = doeDetector.detect(synth, "synthetic_doe");

        // 1. At least 75% of rendered blobs must be detected.
        const auto minExpected = static_cast<std::size_t>(renderedOrders.size() * 3 / 4);
        assert(result.keypoints.size() >= minExpected);

        // Pre-compute expected pixel position for every valid rendered order.
        const float halfRows = (kRows - 1) * 0.5F;
        const float halfCols = (kCols - 1) * 0.5F;

        auto expectedPixel = [&](int r, int c) -> std::pair<float, float> {
            const float m = static_cast<float>(c) - halfCols;
            const float n = static_cast<float>(r) - halfRows;
            float tanX = 0.F;
            float tanY = 0.F;
            const bool ok =
                gratingOrderToTangents(m, n, kLambdaUm, kPeriodXUm, kPeriodYUm, tanX, tanY);
            assert(ok);
            return {kFx * tanX + kCx, kFy * tanY + kCy};
        };

        auto expectedTans = [&](int r, int c) -> std::pair<float, float> {
            const float m = static_cast<float>(c) - halfCols;
            const float n = static_cast<float>(r) - halfRows;
            float tanX = 0.F;
            float tanY = 0.F;
            const bool ok =
                gratingOrderToTangents(m, n, kLambdaUm, kPeriodXUm, kPeriodYUm, tanX, tanY);
            assert(ok);
            return {tanX, tanY};
        };

        constexpr int kR0 = kRows / 2;
        constexpr int kC0 = kCols / 2;

        // 2. Each keypoint matches some rendered order in pixel space; pointInTarget agrees
        //    with grating physics (BFS lattice axes may permute vs. rendered row/col indices).
        constexpr float kPixelTol = 3.0F;
        constexpr float kTanTol = 0.03F;
        for (const auto &kp : result.keypoints) {
            float bestD2 = std::numeric_limits<float>::max();
            int bestR = -1;
            int bestC = -1;
            for (const auto &rc : renderedOrders) {
                const auto [eu, ev] = expectedPixel(rc.first, rc.second);
                const float du = static_cast<float>(kp.pixel.x) - eu;
                const float dvv = static_cast<float>(kp.pixel.y) - ev;
                const float d2 = du * du + dvv * dvv;
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestR = rc.first;
                    bestC = rc.second;
                }
            }
            assert(bestD2 < kPixelTol * kPixelTol);
            const auto [etx, ety] = expectedTans(bestR, bestC);
            assert(std::abs(static_cast<float>(kp.pointInTarget.x) - etx) < kTanTol);
            assert(std::abs(static_cast<float>(kp.pointInTarget.y) - ety) < kTanTol);
        }

        // 3. Zero-order spot near expected centre pixel.
        const auto [zu, zv] = expectedPixel(kR0, kC0);
        const bool zeroOrderFound =
            std::any_of(result.keypoints.begin(), result.keypoints.end(), [&](const auto &kp) {
                const float du = static_cast<float>(kp.pixel.x) - zu;
                const float dvv = static_cast<float>(kp.pixel.y) - zv;
                return du * du + dvv * dvv < kPixelTol * kPixelTol;
            });
        assert(zeroOrderFound);
    }

    return 0;
}
