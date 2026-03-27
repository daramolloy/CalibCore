/**
 * @file test_models_extended.cpp
 * @brief Additional per-model checks (finite project/unproject on sample rays) across all factory
 * models.
 */
#include <cassert>
#include <cmath>
#include <memory>
#include <vector>

#include "calib/core/ModuleFactory.hpp"
#include "calib/core/interfaces/ICameraModel.hpp"

namespace {

bool finiteVec2(const calib::core::Vec2 &v) {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

bool finiteVec3(const calib::core::Vec3 &v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

calib::core::ParameterBlock makeParams(const calib::core::ICameraModel &model) {
    calib::core::ParameterBlock p{};
    p.cameraModelId = model.id();
    p.intrinsics = {.fx = 900.0, .fy = 910.0, .cx = 640.0, .cy = 360.0, .skew = 0.0};

    const auto schema = model.schema();
    const std::size_t nFwd = std::max<std::size_t>(5, schema.forwardCoefficientNames.size());
    const std::size_t nBwd = std::max<std::size_t>(5, schema.backwardCoefficientNames.size());
    p.forwardDistortion = {.name = "test_fwd", .coefficients = std::vector<double>(nFwd, 0.0)};
    p.backwardUndistortion = {.name = "test_bwd", .coefficients = std::vector<double>(nBwd, 0.0)};
    return p;
}

} // namespace

int main() {
    using namespace calib::core;

    const auto modelIds = availableCameraModelIds();
    assert(!modelIds.empty());

    for (const auto &modelId : modelIds) {
        const auto model = createCameraModel(modelId);
        assert(model);
        assert(std::string(model->id()) == modelId);

        const auto schema = model->schema();
        assert(schema.modelId == modelId);
        assert(schema.intrinsicNames.size() == 5);

        auto params = makeParams(*model);
        const Vec3 centerRay{.x = 0.0, .y = 0.0, .z = 1.0};
        const Vec2 centerPx = model->project(centerRay, params);
        assert(finiteVec2(centerPx));

        // Principal-point projection should remain close to center for the optical axis.
        assert(std::abs(centerPx.x - params.intrinsics.cx) < 1e-6);
        assert(std::abs(centerPx.y - params.intrinsics.cy) < 1e-6);

        const Vec3 back = model->unproject(centerPx, params);
        assert(finiteVec3(back));
        assert(back.z >= 0.0);

        // Off-axis rays/pixels should remain finite as well.
        const Vec3 offRay{.x = 0.12, .y = -0.08, .z = 1.0};
        const Vec2 offPx = model->project(offRay, params);
        assert(finiteVec2(offPx));
        const Vec3 offBack = model->unproject(offPx, params);
        assert(finiteVec3(offBack));
    }

    return 0;
}
