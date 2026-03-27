/** @file calib_render.cpp  Plain-C projection / unprojection API backed by calib-models. */
#include "calib_render.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "calib/core/ModuleFactory.hpp"
#include "calib/core/Types.hpp"

// --------------------------------------------------------------------------
// Thread-local error message
// --------------------------------------------------------------------------
namespace {
thread_local std::string gLastError;

void setError(const std::string &msg) {
    gLastError = msg;
}

// Build a ParameterBlock from the flat C arguments.
calib::core::ParameterBlock makeParams(const char *modelId, double fx, double fy, double cx,
                                       double cy, double skew, const double *fwdCoeffs, int nFwd,
                                       const double *bwdCoeffs, int nBwd) {
    calib::core::ParameterBlock p{};
    p.cameraModelId = modelId;
    p.intrinsics.fx = fx;
    p.intrinsics.fy = fy;
    p.intrinsics.cx = cx;
    p.intrinsics.cy = cy;
    p.intrinsics.skew = skew;
    if (fwdCoeffs && nFwd > 0) {
        p.forwardDistortion.coefficients.assign(fwdCoeffs, fwdCoeffs + nFwd);
    }
    if (bwdCoeffs && nBwd > 0) {
        p.backwardUndistortion.coefficients.assign(bwdCoeffs, bwdCoeffs + nBwd);
    }
    return p;
}

// Lazily build and cache the static model-id string table used by calib_list_models().
// The table is rebuilt once at first call (or when the registry changes, which it won't
// at runtime).
const char *const *buildModelTable() {
    static std::vector<std::string> ids;
    static std::vector<const char *> ptrs;
    static std::once_flag once;
    std::call_once(once, []() {
        ids = calib::core::availableCameraModelIds();
        ptrs.reserve(ids.size() + 1);
        for (const auto &s : ids) {
            ptrs.push_back(s.c_str());
        }
        ptrs.push_back(nullptr);
    });
    return ptrs.data();
}

} // namespace

// --------------------------------------------------------------------------
// Public C API
// --------------------------------------------------------------------------
extern "C" {

int calib_project(const char *modelId, double fx, double fy, double cx, double cy, double skew,
                  const double *fwdCoeffs, int nFwd, const double *bwdCoeffs, int nBwd,
                  const double *ptsXyz, int nPts, double *outUv) {
    if (!modelId || !ptsXyz || !outUv) {
        setError("null argument");
        return -1;
    }
    std::shared_ptr<calib::core::ICameraModel> model;
    try {
        model = calib::core::createCameraModel(modelId);
    } catch (const std::exception &e) {
        setError(e.what());
        return -1;
    }
    const auto params = makeParams(modelId, fx, fy, cx, cy, skew, fwdCoeffs, nFwd, bwdCoeffs, nBwd);
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < nPts; ++i) {
        const calib::core::Vec3 pt{ptsXyz[3 * i], ptsXyz[3 * i + 1], ptsXyz[3 * i + 2]};
        if (pt.z < 1e-9) {
            outUv[2 * i] = kNaN;
            outUv[2 * i + 1] = kNaN;
            continue;
        }
        const calib::core::Vec2 px = model->project(pt, params);
        outUv[2 * i] = px.x;
        outUv[2 * i + 1] = px.y;
    }
    return 0;
}

int calib_unproject(const char *modelId, double fx, double fy, double cx, double cy, double skew,
                    const double *fwdCoeffs, int nFwd, const double *bwdCoeffs, int nBwd,
                    const double *pixelsUv, int nPts, double *outXyz) {
    if (!modelId || !pixelsUv || !outXyz) {
        setError("null argument");
        return -1;
    }
    std::shared_ptr<calib::core::ICameraModel> model;
    try {
        model = calib::core::createCameraModel(modelId);
    } catch (const std::exception &e) {
        setError(e.what());
        return -1;
    }
    const auto params = makeParams(modelId, fx, fy, cx, cy, skew, fwdCoeffs, nFwd, bwdCoeffs, nBwd);
    for (int i = 0; i < nPts; ++i) {
        const calib::core::Vec2 px{pixelsUv[2 * i], pixelsUv[2 * i + 1]};
        const calib::core::Vec3 ray = model->unproject(px, params);
        outXyz[3 * i] = ray.x;
        outXyz[3 * i + 1] = ray.y;
        outXyz[3 * i + 2] = ray.z;
    }
    return 0;
}

const char *const *calib_list_models(void) {
    return buildModelTable();
}

const char *calib_last_error(void) {
    return gLastError.c_str();
}

} // extern "C"
