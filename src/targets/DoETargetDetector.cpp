/**
 * @file DoETargetDetector.cpp
 * @brief DoE spot detection: blobs → lattice @c du,@c dv → centre anchor → unbounded BFS labeling.
 *
 * Pipeline: @c SimpleBlobDetector (with CLAHE fallback) + @c adaptiveThreshold / @c findContours →
 * estimate lattice @c du,@c dv from NN vectors →
 * pick anchor at pattern centre (Gaussian response fit) → BFS from lattice origin @c (0,0) with no
 * fixed rows/cols → map integer order offsets @c (r,c) to @c pointInTarget using the coupled 2D
 * grating equation (@c u_x=m\lambda/d_x, @c u_y=n\lambda/d_y, @c u_z=\sqrt{1-u_x^2-u_y^2}, tangents
 * @c u_x/u_z, @c u_y/u_z).
 */
#include "calib/targets/DoETargetDetector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <unordered_set>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

namespace calib::targets {

namespace {

/**
 * 2D rectangular grating at normal incidence: direction sines u_x = mλ/d_x, u_y = nλ/d_y.
 * Propagating (real) orders satisfy u_x² + u_y² < 1; u_z = √(1 − u_x² − u_y²).
 * Returns tangents (u_x/u_z, u_y/u_z) matching the solver's (x,y,1) ray convention.
 */
bool gratingOrderToRayTangents(double orderM, double orderN, double wavelengthUm, double periodXUm,
                               double periodYUm, double &outTanX, double &outTanY) {
    const double ux = orderM * wavelengthUm / periodXUm;
    const double uy = orderN * wavelengthUm / periodYUm;
    const double s2 = ux * ux + uy * uy;
    if (s2 >= 1.0 - 1e-15) {
        return false;
    }
    const double uz = std::sqrt(1.0 - s2);
    outTanX = ux / uz;
    outTanY = uy / uz;
    return true;
}

// --- Internal helpers (blob extraction, lattice inference, labeling) ---

struct DoEBlob {
    cv::Point2f pt{};
    float response{0.F};
};

/** Refine integer blob location to a subpixel peak in a small ROI. */
void refineBlobCentroid(const cv::Mat &gray, cv::Point2f &pt) {
    constexpr int kHalf = 8;
    const int xi = static_cast<int>(std::lround(pt.x));
    const int yi = static_cast<int>(std::lround(pt.y));
    const cv::Rect roi(xi - kHalf, yi - kHalf, 2 * kHalf + 1, 2 * kHalf + 1);
    const cv::Rect bounds(0, 0, gray.cols, gray.rows);
    const cv::Rect clipped = roi & bounds;
    if (clipped.width < 3 || clipped.height < 3) {
        return;
    }
    const cv::Mat patch = gray(clipped);
    cv::Mat bin{};
    cv::threshold(patch, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    std::vector<std::vector<cv::Point>> contours{};
    cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Point> *bestContour = nullptr;
    double bestArea = 0.0;
    for (auto &c : contours) {
        const double a = std::abs(cv::contourArea(c));
        if (a > bestArea) {
            bestArea = a;
            bestContour = &c;
        }
    }
    if (bestContour != nullptr && bestContour->size() >= 5U) {
        const cv::RotatedRect ell = cv::fitEllipse(*bestContour);
        pt.x = static_cast<float>(clipped.x) + ell.center.x;
        pt.y = static_cast<float>(clipped.y) + ell.center.y;
        return;
    }
    const cv::Moments mu = cv::moments(bin, true);
    if (mu.m00 > 1e-6) {
        pt.x = static_cast<float>(clipped.x) + static_cast<float>(mu.m10 / mu.m00);
        pt.y = static_cast<float>(clipped.y) + static_cast<float>(mu.m01 / mu.m00);
    }
}

/**
 * Bright laser/DoE spots on dark field: local adaptive threshold → external contours → centroids.
 * Complements SimpleBlobDetector when global threshold sweeps miss weak or unevenly lit spots.
 */
void appendBlobsFromAdaptiveThresholdContours(const cv::Mat &smooth, float minArea, float maxArea,
                                              std::vector<cv::KeyPoint> &kps) {
    const int minDim = std::min(smooth.cols, smooth.rows);
    int block = std::max(11, std::min(127, minDim / 8));
    if ((block & 1) == 0) {
        ++block;
    }
    const double kC = 5.0;

    auto nearExisting = [&](float x, float y) {
        const float nx = x;
        const float ny = y;
        for (const auto &kp : kps) {
            const float dx = kp.pt.x - nx;
            const float dy = kp.pt.y - ny;
            if (dx * dx + dy * dy < 9.0F) {
                return true;
            }
        }
        return false;
    };

    auto processBinary = [&](const cv::Mat &bin) {
        std::vector<std::vector<cv::Point>> contours{};
        cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto &cnt : contours) {
            const double a = std::abs(cv::contourArea(cnt));
            if (a < static_cast<double>(minArea) || a > static_cast<double>(maxArea)) {
                continue;
            }
            const cv::Moments mu = cv::moments(cnt, true);
            if (mu.m00 < 1e-6) {
                continue;
            }
            const float x = static_cast<float>(mu.m10 / mu.m00);
            const float y = static_cast<float>(mu.m01 / mu.m00);
            if (nearExisting(x, y)) {
                continue;
            }
            kps.emplace_back(cv::Point2f(x, y), std::max(3.F, static_cast<float>(std::sqrt(a))),
                             -1.F, static_cast<float>(a), 0, -1);
        }
    };

    for (int method : {cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::ADAPTIVE_THRESH_MEAN_C}) {
        cv::Mat bin{};
        cv::adaptiveThreshold(smooth, bin, 255, method, cv::THRESH_BINARY, block, kC);
        processBinary(bin);
    }
}

/** Multi-stage blob detection with deduplication by minimum pixel distance. */
void detectBlobsRobust(const cv::Mat &gray, std::vector<DoEBlob> &out) {
    out.clear();
    const double imageArea = static_cast<double>(gray.cols * gray.rows);
    // High-res diffuse DoE spots can have contour area ~20–40 px² after blur; older
    // min(imageArea/8000, 50) forced minArea=50 and rejected all blobs on typical PNGs.
    const float minArea = static_cast<float>(std::clamp(imageArea / 150000.0, 4.0, 22.0));
    const float maxArea = static_cast<float>(std::max(500.0, imageArea / 25.0));

    auto runDetector = [&](const cv::Mat &src) {
        cv::SimpleBlobDetector::Params blobParams{};
        // Defaults are tuned for dark blobs; DoE / laser spots are bright on dark background.
        blobParams.minThreshold = 5.F;
        blobParams.maxThreshold = 260.F;
        blobParams.thresholdStep = 10.F;
        blobParams.minRepeatability = 1U;
        blobParams.minDistBetweenBlobs = 2.F;
        blobParams.filterByColor = true;
        blobParams.blobColor = 255;
        blobParams.filterByArea = true;
        blobParams.minArea = minArea;
        blobParams.maxArea = maxArea;
        // Soft / non-uniform spots fail tight shape filters; rely on area + NMS below.
        blobParams.filterByInertia = false;
        blobParams.filterByConvexity = false;
        blobParams.filterByCircularity = false;

        const auto detector = cv::SimpleBlobDetector::create(blobParams);
        std::vector<cv::KeyPoint> kps{};
        detector->detect(src, kps);
        return kps;
    };

    cv::Mat smooth{};
    cv::GaussianBlur(gray, smooth, cv::Size(3, 3), 0.0);
    std::vector<cv::KeyPoint> kps = runDetector(smooth);

    if (kps.size() < 4U) {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.5, cv::Size(8, 8));
        cv::Mat enhanced{};
        clahe->apply(gray, enhanced);
        cv::GaussianBlur(enhanced, smooth, cv::Size(3, 3), 0.0);
        const auto k2 = runDetector(smooth);
        if (k2.size() > kps.size()) {
            kps = k2;
        }
    }

    appendBlobsFromAdaptiveThresholdContours(smooth, minArea, maxArea, kps);

    std::sort(kps.begin(), kps.end(),
              [](const cv::KeyPoint &a, const cv::KeyPoint &b) { return a.response > b.response; });

    // Greedy NMS by response order: merge duplicate detections from SimpleBlobDetector / CLAHE /
    // adaptive contours at nearly the same pixel (no cap on how many blobs are kept — FOV can yield
    // hundreds to thousands of spots).
    constexpr float kMergeMinCenterDistPx = 3.F;
    const float minDist2 = kMergeMinCenterDistPx * kMergeMinCenterDistPx;
    std::vector<DoEBlob> picked{};
    picked.reserve(kps.size());
    for (const auto &kp : kps) {
        bool dup = false;
        for (const auto &p : picked) {
            const float dx = kp.pt.x - p.pt.x;
            const float dy = kp.pt.y - p.pt.y;
            if (dx * dx + dy * dy < minDist2) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            picked.push_back({kp.pt, kp.response});
        }
    }
    out = std::move(picked);
}

/**
 * Nearest-neighbor displacement vectors → two dominant lattice steps @c du, @c dv
 * (perspective-tolerant). Uses k-NN in image space and median scales along each direction.
 */
bool estimateLatticeStepsFromNeighbors(const std::vector<DoEBlob> &blobs, cv::Point2f &du,
                                       cv::Point2f &dv) {
    const int n = static_cast<int>(blobs.size());
    if (n < 4) {
        return false;
    }
    const int kNn = std::min(8, n - 1);
    std::vector<cv::Point2f> vecs{};
    vecs.reserve(static_cast<std::size_t>(n * kNn));

    std::vector<std::pair<float, int>> distIdx{};
    distIdx.reserve(static_cast<std::size_t>(n));

    for (int i = 0; i < n; ++i) {
        distIdx.clear();
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            const float dx =
                blobs[static_cast<std::size_t>(j)].pt.x - blobs[static_cast<std::size_t>(i)].pt.x;
            const float dy =
                blobs[static_cast<std::size_t>(j)].pt.y - blobs[static_cast<std::size_t>(i)].pt.y;
            distIdx.emplace_back(dx * dx + dy * dy, j);
        }
        std::partial_sort(distIdx.begin(), distIdx.begin() + kNn, distIdx.end(),
                          [](const auto &a, const auto &b) { return a.first < b.first; });
        for (int t = 0; t < kNn; ++t) {
            const int j = distIdx[static_cast<std::size_t>(t)].second;
            cv::Point2f v =
                blobs[static_cast<std::size_t>(j)].pt - blobs[static_cast<std::size_t>(i)].pt;
            const float len = std::sqrt(v.x * v.x + v.y * v.y);
            if (len < 2.F) {
                continue;
            }
            // Fold to [0, pi) so +step and -step are same line (k-means stability).
            if (v.x < 0.F || (std::abs(v.x) < 1e-6F && v.y < 0.F)) {
                v = -v;
            }
            vecs.push_back(v);
        }
    }
    if (vecs.size() < 8U) {
        return false;
    }

    cv::Mat samples(static_cast<int>(vecs.size()), 2, CV_32F);
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        samples.at<float>(static_cast<int>(i), 0) = vecs[i].x;
        samples.at<float>(static_cast<int>(i), 1) = vecs[i].y;
    }
    cv::Mat labels{};
    cv::Mat centers{};
    const cv::TermCriteria tc(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 25, 0.1);
    const double compactness =
        cv::kmeans(samples, 2, labels, tc, 5, cv::KMEANS_PP_CENTERS, centers);
    (void)compactness;
    if (centers.rows != 2) {
        return false;
    }
    du = {centers.at<float>(0, 0), centers.at<float>(0, 1)};
    dv = {centers.at<float>(1, 0), centers.at<float>(1, 1)};
    if (cv::norm(du) < 1e-3 || cv::norm(dv) < 1e-3) {
        return false;
    }
    // Orthogonalize dv against du (local shear): use Gram–Schmidt for stable row/col walks.
    const cv::Point2f duu = du * (1.F / static_cast<float>(cv::norm(du)));
    const float proj = dv.x * duu.x + dv.y * duu.y;
    dv = dv - duu * proj;
    if (cv::norm(dv) < 1e-3F) {
        return false;
    }
    dv = dv * (1.F / static_cast<float>(cv::norm(dv)));
    // Restore physical step scales (median NN length along each direction).
    std::vector<float> lu{};
    std::vector<float> lv{};
    for (const auto &v : vecs) {
        const float au = std::abs(v.x * duu.x + v.y * duu.y);
        const float dvNorm = static_cast<float>(cv::norm(dv));
        const float av = std::abs(v.x * dv.x + v.y * dv.y) / std::max(1e-6F, dvNorm);
        lu.push_back(au);
        lv.push_back(av);
    }
    std::nth_element(lu.begin(), lu.begin() + lu.size() / 2, lu.end());
    std::nth_element(lv.begin(), lv.begin() + lv.size() / 2, lv.end());
    const float mu = lu[lu.size() / 2];
    const float mv = lv[lv.size() / 2];
    du = duu * std::max(3.F, mu);
    dv = dv * std::max(3.F, mv);
    const float cross = std::abs(du.x * dv.y - du.y * dv.x);
    return cross > 1e-2F;
}

/** When k-means lattice inference fails: median nearest-neighbour spacing → axis-aligned @c du,@c
 * dv. */
bool estimateLatticeAxisAlignedFallback(const std::vector<DoEBlob> &blobs, cv::Point2f &du,
                                        cv::Point2f &dv) {
    const int n = static_cast<int>(blobs.size());
    if (n < 4) {
        return false;
    }
    std::vector<float> minD2(static_cast<std::size_t>(n), std::numeric_limits<float>::max());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            const float dx =
                blobs[static_cast<std::size_t>(j)].pt.x - blobs[static_cast<std::size_t>(i)].pt.x;
            const float dy =
                blobs[static_cast<std::size_t>(j)].pt.y - blobs[static_cast<std::size_t>(i)].pt.y;
            const float d2 = dx * dx + dy * dy;
            if (d2 < minD2[static_cast<std::size_t>(i)]) {
                minD2[static_cast<std::size_t>(i)] = d2;
            }
        }
    }
    std::vector<float> dists{};
    dists.reserve(static_cast<std::size_t>(n));
    for (float d2 : minD2) {
        if (d2 < 1e12F && d2 > 1e-6F) {
            dists.push_back(std::sqrt(d2));
        }
    }
    if (dists.size() < 4U) {
        return false;
    }
    std::nth_element(dists.begin(), dists.begin() + static_cast<int>(dists.size() / 2),
                     dists.end());
    const float step = dists[static_cast<std::size_t>(dists.size() / 2)];
    if (step < 3.F) {
        return false;
    }
    du = {step, 0.F};
    dv = {0.F, step};
    return true;
}

/** Index of closest unused blob to @p target within @p maxDist2 squared distance. */
int findNearestUnassigned(const std::vector<DoEBlob> &blobs, const std::vector<char> &used,
                          const cv::Point2f &target, float maxDist2) {
    int best = -1;
    float bestD2 = maxDist2;
    for (int i = 0; i < static_cast<int>(blobs.size()); ++i) {
        if (used[static_cast<std::size_t>(i)]) {
            continue;
        }
        const float dx = blobs[static_cast<std::size_t>(i)].pt.x - target.x;
        const float dy = blobs[static_cast<std::size_t>(i)].pt.y - target.y;
        const float d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
            bestD2 = d2;
            best = i;
        }
    }
    return best;
}

// --- Gaussian response fit (subpixel pattern centre) ---

// Fit a separable 2D Gaussian to blob response values via log-linearisation.
// Model: log(r_i) = a0 + a1*x + a2*y + a3*x^2 + a4*y^2   (5 unknowns, linear in coefficients)
// Centre: cx = -a1/(2*a3),  cy = -a2/(2*a4)
// Requires a3 < 0 and a4 < 0 (concave = actual peak, not saddle).
// Returns false when the fit is degenerate or the peak lies outside the blob cloud.
bool fitGaussianCentre(const std::vector<DoEBlob> &blobs, cv::Point2f &centre) {
    const int n = static_cast<int>(blobs.size());
    if (n < 5) {
        return false;
    }
    cv::Mat A(n, 5, CV_64F);
    cv::Mat b(n, 1, CV_64F);
    for (int i = 0; i < n; ++i) {
        const double x = static_cast<double>(blobs[static_cast<std::size_t>(i)].pt.x);
        const double y = static_cast<double>(blobs[static_cast<std::size_t>(i)].pt.y);
        const double r = static_cast<double>(blobs[static_cast<std::size_t>(i)].response);
        if (r <= 0.0) {
            return false;
        }
        A.at<double>(i, 0) = 1.0;
        A.at<double>(i, 1) = x;
        A.at<double>(i, 2) = y;
        A.at<double>(i, 3) = x * x;
        A.at<double>(i, 4) = y * y;
        b.at<double>(i, 0) = std::log(r);
    }
    cv::Mat coeffs;
    if (!cv::solve(A, b, coeffs, cv::DECOMP_SVD)) {
        return false;
    }
    const double a1 = coeffs.at<double>(1);
    const double a2 = coeffs.at<double>(2);
    const double a3 = coeffs.at<double>(3);
    const double a4 = coeffs.at<double>(4);
    // Degenerate if curvature is non-negative (saddle or upward bowl, not a peak).
    if (a3 >= -1e-12 || a4 >= -1e-12) {
        return false;
    }
    const float fittedCx = static_cast<float>(-a1 / (2.0 * a3));
    const float fittedCy = static_cast<float>(-a2 / (2.0 * a4));
    // Sanity: reject if peak is far outside the blob cloud (badly conditioned fit).
    float xMin = std::numeric_limits<float>::infinity();
    float xMax = -std::numeric_limits<float>::infinity();
    float yMin = std::numeric_limits<float>::infinity();
    float yMax = -std::numeric_limits<float>::infinity();
    for (const auto &bk : blobs) {
        xMin = std::min(xMin, bk.pt.x);
        xMax = std::max(xMax, bk.pt.x);
        yMin = std::min(yMin, bk.pt.y);
        yMax = std::max(yMax, bk.pt.y);
    }
    const float margin = 0.25F * std::max(xMax - xMin, yMax - yMin);
    if (fittedCx < xMin - margin || fittedCx > xMax + margin || fittedCy < yMin - margin ||
        fittedCy > yMax + margin) {
        return false;
    }
    centre = {fittedCx, fittedCy};
    return true;
}

// Anchor = largest-response blob nearest the fitted Gaussian peak of the response field.
// The DoE zero-order (undiffracted) spot is the brightest; the diffraction envelope falls off
// roughly as a Gaussian from centre outward, so the fitted peak gives a subpixel-accurate
// estimate of the pattern centre regardless of rotation or partial coverage.
// Fallback chain: Gaussian fit → bbox midpoint → globally strongest response.
int pickAnchorBlobIndex(const std::vector<DoEBlob> &blobs) {
    // Attempt subpixel Gaussian fit.
    cv::Point2f centre{0.F, 0.F};
    if (!fitGaussianCentre(blobs, centre)) {
        // Fallback: midpoint of the bounding box (rotation-robust, unlike blob centroid).
        float xMin = std::numeric_limits<float>::infinity();
        float xMax = -std::numeric_limits<float>::infinity();
        float yMin = std::numeric_limits<float>::infinity();
        float yMax = -std::numeric_limits<float>::infinity();
        for (const auto &b : blobs) {
            xMin = std::min(xMin, b.pt.x);
            xMax = std::max(xMax, b.pt.x);
            yMin = std::min(yMin, b.pt.y);
            yMax = std::max(yMax, b.pt.y);
        }
        centre = {(xMin + xMax) * 0.5F, (yMin + yMax) * 0.5F};
    }

    // Find blob with highest response within the inner 40% band around the centre.
    float xMin2 = std::numeric_limits<float>::infinity();
    float xMax2 = -std::numeric_limits<float>::infinity();
    float yMin2 = std::numeric_limits<float>::infinity();
    float yMax2 = -std::numeric_limits<float>::infinity();
    for (const auto &b : blobs) {
        xMin2 = std::min(xMin2, b.pt.x);
        xMax2 = std::max(xMax2, b.pt.x);
        yMin2 = std::min(yMin2, b.pt.y);
        yMax2 = std::max(yMax2, b.pt.y);
    }
    constexpr float kBand = 0.40F;
    const float hx = (xMax2 - xMin2) * kBand * 0.5F;
    const float hy = (yMax2 - yMin2) * kBand * 0.5F;

    int bestInBand = -1;
    float bestResponseInBand = -1.F;
    int bestGlobal = 0;
    float bestResponseGlobal = -1.F;

    for (int i = 0; i < static_cast<int>(blobs.size()); ++i) {
        const auto &bk = blobs[static_cast<std::size_t>(i)];
        if (bk.response > bestResponseGlobal) {
            bestResponseGlobal = bk.response;
            bestGlobal = i;
        }
        if (std::abs(bk.pt.x - centre.x) <= hx && std::abs(bk.pt.y - centre.y) <= hy &&
            bk.response > bestResponseInBand) {
            bestResponseInBand = bk.response;
            bestInBand = i;
        }
    }
    return bestInBand >= 0 ? bestInBand : bestGlobal;
}

// --- Grid labeling (unbounded lattice from centre) ---

inline uint64_t latticeCellKey(int r, int c) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(r)) << 32U) | static_cast<uint32_t>(c);
}

/** BFS from anchor at lattice @c (0,0); no fixed grid size — blob count may vary per frame. */
bool labelBlobsFromCentre(const std::vector<DoEBlob> &blobs, cv::Point2f du, cv::Point2f dv,
                          std::vector<std::pair<int, std::pair<int, int>>> &outLabeled) {
    outLabeled.clear();
    const int n = static_cast<int>(blobs.size());
    if (n < 1) {
        return false;
    }

    const float step = std::min(cv::norm(du), cv::norm(dv));
    const float tol2 = std::max(25.F, (0.42F * step) * (0.42F * step));

    const int anchorIdx = pickAnchorBlobIndex(blobs);
    constexpr int r0 = 0;
    constexpr int c0 = 0;

    std::vector<char> assignedBlob(static_cast<std::size_t>(n), 0);
    std::unordered_set<uint64_t> taken{};
    taken.reserve(static_cast<std::size_t>(n) * 4U);

    struct Node {
        int bi{};
        int r{};
        int c{};
    };
    std::queue<Node> q{};
    q.push({anchorIdx, r0, c0});
    assignedBlob[static_cast<std::size_t>(anchorIdx)] = 1;
    taken.insert(latticeCellKey(r0, c0));
    outLabeled.push_back({anchorIdx, {r0, c0}});

    const struct {
        cv::Point2f delta;
        int dr;
        int dc;
    } kDirs[] = {
        {du, 0, 1},
        {-du, 0, -1},
        {dv, 1, 0},
        {-dv, -1, 0},
    };

    while (!q.empty()) {
        const Node cur = q.front();
        q.pop();
        const cv::Point2f base = blobs[static_cast<std::size_t>(cur.bi)].pt;
        for (const auto &dir : kDirs) {
            const int nr = cur.r + dir.dr;
            const int nc = cur.c + dir.dc;
            const uint64_t cell = latticeCellKey(nr, nc);
            if (taken.count(cell) != 0U) {
                continue;
            }
            const cv::Point2f pred = base + dir.delta;
            const int j = findNearestUnassigned(blobs, assignedBlob, pred, tol2);
            if (j < 0) {
                continue;
            }
            assignedBlob[static_cast<std::size_t>(j)] = 1;
            taken.insert(cell);
            outLabeled.push_back({j, {nr, nc}});
            q.push({j, nr, nc});
        }
    }

    return static_cast<int>(outLabeled.size()) >= 4;
}

/** Stable non-negative @c pointId for lattice offset @c (r,c) (roughly |r|,|c| < 16384). */
constexpr int kLatticeIdBias = 16384;
constexpr int kLatticeIdRange = 32768; // ri, ci in [0, 32767]
inline int packLatticePointId(int r, int c) {
    const int ri = r + kLatticeIdBias;
    const int ci = c + kLatticeIdBias;
    if (ri < 0 || ri >= kLatticeIdRange || ci < 0 || ci >= kLatticeIdRange) {
        return -1;
    }
    // 15 + 15 bits → always fits in int31 (positive).
    return (ri << 15) | ci;
}

} // namespace

// --- DoETargetDetector public API ---

DoETargetDetector::DoETargetDetector(float wavelengthUm, float periodXUm, float periodYUm)
    : wavelengthUm_(wavelengthUm), periodXUm_(periodXUm), periodYUm_(periodYUm) {}

const char *DoETargetDetector::id() const {
    return "doe";
}

core::CaptureRequirements DoETargetDetector::captureRequirements() const {
    return {.policy = core::CaptureRequirements::Policy::SingleFrame, .minFrames = 1};
}

core::FrameObservations DoETargetDetector::detect(const cv::Mat &image,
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

    std::vector<DoEBlob> blobs{};
    detectBlobsRobust(gray, blobs);
    if (blobs.size() < 4U) {
        return out;
    }

    cv::Point2f du{};
    cv::Point2f dv{};
    std::vector<std::pair<int, std::pair<int, int>>> labeled{};
    const bool km = estimateLatticeStepsFromNeighbors(blobs, du, dv);
    bool ok = km && labelBlobsFromCentre(blobs, du, dv, labeled);
    if (!ok) {
        labeled.clear();
        const bool ax = estimateLatticeAxisAlignedFallback(blobs, du, dv);
        ok = ax && labelBlobsFromCentre(blobs, du, dv, labeled);
    }
    if (!ok) {
        return out;
    }

    std::sort(labeled.begin(), labeled.end(),
              [](const std::pair<int, std::pair<int, int>> &a,
                 const std::pair<int, std::pair<int, int>> &b) {
                  if (a.second.first != b.second.first) {
                      return a.second.first < b.second.first;
                  }
                  return a.second.second < b.second.second;
              });

    const double wavelengthUm = std::max(1e-9, static_cast<double>(wavelengthUm_));
    const double periodXUm = std::max(1e-9, static_cast<double>(periodXUm_));
    const double periodYUm = std::max(1e-9, static_cast<double>(periodYUm_));

    out.keypoints.reserve(labeled.size());
    for (const auto &item : labeled) {
        const int bi = item.first;
        const int r = item.second.first;
        const int c = item.second.second;
        DoEBlob b = blobs[static_cast<std::size_t>(bi)];
        refineBlobCentroid(gray, b.pt);

        // Integer offsets (c,r) from anchor = diffraction orders (m,n) along du / dv axes.
        const double orderM = static_cast<double>(c);
        const double orderN = static_cast<double>(r);
        double tanThetaX = 0.0;
        double tanThetaY = 0.0;
        if (!gratingOrderToRayTangents(orderM, orderN, wavelengthUm, periodXUm, periodYUm,
                                       tanThetaX, tanThetaY)) {
            continue;
        }

        const int pid = packLatticePointId(r, c);
        if (pid < 0) {
            continue;
        }

        core::KeypointObservation obs{};
        obs.pointId = pid;
        obs.pixel.x = b.pt.x;
        obs.pixel.y = b.pt.y;
        obs.pointInTarget.x = tanThetaX;
        obs.pointInTarget.y = tanThetaY;
        obs.pointInTarget.z = 1.0;
        obs.confidence = static_cast<double>(std::max(b.response, 1e-6F));
        out.keypoints.push_back(obs);
    }
    return out;
}

core::DetectionQuality DoETargetDetector::evaluate(const core::ObservationSet &observations) const {
    if (observations.frames.empty()) {
        return {.valid = false, .score = 0.0, .reason = "No frames provided"};
    }

    const auto minFrames = captureRequirements().minFrames;
    std::size_t validFrames = 0;
    std::size_t maxPointsInFrame = 0;
    std::size_t sumPoints = 0;

    for (const auto &frame : observations.frames) {
        if (!frame.keypoints.empty()) {
            ++validFrames;
        }
        maxPointsInFrame = std::max(maxPointsInFrame, frame.keypoints.size());
        sumPoints += frame.keypoints.size();
    }

    const double avgPoints =
        observations.frames.empty()
            ? 0.0
            : static_cast<double>(sumPoints) / static_cast<double>(observations.frames.size());
    // Score: emphasize best frame (partial patterns) and average density — no fixed grid size.
    constexpr double kReferenceCount = 30.0;
    const double scoreFromMax =
        std::min(1.0, static_cast<double>(maxPointsInFrame) / kReferenceCount);
    const double scoreFromAvg = std::min(1.0, avgPoints / kReferenceCount);
    const double score = std::max(scoreFromMax, scoreFromAvg);

    if (validFrames < minFrames) {
        return {.valid = false,
                .score = std::min(1.0, static_cast<double>(validFrames) /
                                           static_cast<double>(minFrames)),
                .reason = "Not enough valid DoE detections"};
    }

    constexpr std::size_t kMinPointsPerFrame = 6;
    if (maxPointsInFrame < kMinPointsPerFrame) {
        return {.valid = false,
                .score = score,
                .reason = "Insufficient DoE correspondences (need more labeled spots per frame)"};
    }

    return {.valid = true, .score = score, .reason = "ok"};
}

std::shared_ptr<core::ITargetDetector> DoETargetDetector::cloneForParallelDetection() const {
    return std::make_shared<DoETargetDetector>(wavelengthUm_, periodXUm_, periodYUm_);
}

} // namespace calib::targets
