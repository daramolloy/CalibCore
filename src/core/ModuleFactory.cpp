/**
 * @file ModuleFactory.cpp
 * @brief Maps string ids to concrete target, model, solver, and EEPROM implementations.
 */
#include "calib/core/ModuleFactory.hpp"

#include "calib/core/CalibrationRunConfig.hpp"

#include <algorithm>
#include <stdexcept>

#include "calib/eeprom/BasicEepromLayout.hpp"
#include "calib/eeprom/PackedIntrinsicEepromLayout.hpp"
#include "calib/models/BrownConradyModel.hpp"
#include "calib/models/BrownConradyThinPrismModel.hpp"
#include "calib/models/DivisionDistortionModel.hpp"
#include "calib/models/DoubleSphereCamModel.hpp"
#include "calib/models/ExtendedUnifiedCamModel.hpp"
#include "calib/models/GenericBSplineModel.hpp"
#include "calib/models/KannalaBrandtFisheyeModel.hpp"
#include "calib/models/OpenCVFisheyeModel.hpp"
#include "calib/models/PinholeKModel.hpp"
#include "calib/models/PinholeModel.hpp"
#include "calib/models/PinholeRadTanDualModel.hpp"
#include "calib/models/PinholeSymmetricRadialPolyModel.hpp"
#include "calib/models/RadialPolyCamModel.hpp"
#include "calib/models/RationalFunctionModel.hpp"
#include "calib/models/ScaramuzzaOCamModel.hpp"
#include "calib/models/UnifiedOmniCamModel.hpp"
#include "calib/solvers/CeresSolver.hpp"
#include "calib/targets/AprilTagTargetDetector.hpp"
#include "calib/targets/ArucoGridTargetDetector.hpp"
#include "calib/targets/AsymmetricCircleGridTargetDetector.hpp"
#include "calib/targets/CharucoTargetDetector.hpp"
#include "calib/targets/CheckerboardTargetDetector.hpp"
#include "calib/targets/CircularGridTargetDetector.hpp"
#include "calib/targets/DoETargetDetector.hpp"

namespace calib::core {

std::vector<std::string> availableTargetIds() {
    return {"checkerboard",       "charuco",    "apriltag", "circular",
            "asymmetric_circles", "aruco_grid", "doe"};
}

std::vector<std::string> availableCameraModelIds() {
    return {"pinhole",
            "pinhole_k",
            "brown_conrady",
            "brown_conrady_thin_prism",
            "pinhole_radtan_dual",
            "radial_poly_cam",
            "kannala_brandt_fisheye",
            "opencv_fisheye",
            "division_distortion",
            "pinhole_radial_symmetric",
            "omni",
            "double_sphere",
            "eucm",
            "scaramuzza_ocam",
            "rational_function",
            "generic_bspline"};
}

std::vector<std::string> availableSolverIds() {
    return {"ceres"};
}

std::vector<std::string> availableEepromLayoutIds() {
    return {"basic_v1", "intrinsic_crc32_v1"};
}

std::shared_ptr<ITargetDetector> createTargetDetector(const std::string &id,
                                                      const TargetFactoryOptions &options) {
    return createTargetDetector(id, options, makeDefaultCalibrationRunConfig());
}

std::shared_ptr<ITargetDetector> createTargetDetector(const std::string &id,
                                                      const TargetFactoryOptions &options,
                                                      const CalibrationRunConfig &runConfig) {
    if (id == "checkerboard") {
        targets::CheckerboardDetectionPolicy policy{};
        policy.maxQuadAngleDeviationDeg = runConfig.pipeline.checkerboard.maxQuadAngleDeviationDeg;
        policy.maxSideLengthRatio = runConfig.pipeline.checkerboard.maxSideLengthRatio;
        policy.maxHomographyRmsPx = runConfig.pipeline.checkerboard.maxHomographyRmsPx;
        return std::make_shared<targets::CheckerboardTargetDetector>(
            options.rows, options.cols, options.squareSizeMeters, policy);
    }
    if (id == "charuco") {
        return std::make_shared<targets::CharucoTargetDetector>(
            options.rows, options.cols, options.squareSizeMeters, options.markerSizeMeters);
    }
    if (id == "apriltag") {
        return std::make_shared<targets::AprilTagTargetDetector>(
            options.tagSizeMeters, options.tagSpacingMeters, options.aprilTagLayoutColumns,
            options.aprilTagLayoutRows);
    }
    if (id == "circular") {
        const bool skipInternalClahe = runConfig.pipeline.frameQuality.claheEnabled;
        return std::make_shared<targets::CircularGridTargetDetector>(
            options.rows, options.cols, options.squareSizeMeters, skipInternalClahe);
    }
    if (id == "asymmetric_circles") {
        const bool skipInternalClahe = runConfig.pipeline.frameQuality.claheEnabled;
        return std::make_shared<targets::AsymmetricCircleGridTargetDetector>(
            options.rows, options.cols, options.squareSizeMeters, skipInternalClahe);
    }
    if (id == "aruco_grid") {
        float sep = options.squareSizeMeters - options.markerSizeMeters;
        if (sep < 1e-5F) {
            sep = 0.25F * std::max(1e-6F, options.markerSizeMeters);
        }
        return std::make_shared<targets::ArucoGridTargetDetector>(options.cols, options.rows,
                                                                  options.markerSizeMeters, sep);
    }
    if (id == "doe") {
        return std::make_shared<targets::DoETargetDetector>(
            options.doEWavelengthUm, options.doEPeriodXUm, options.doEPeriodYUm);
    }
    throw std::invalid_argument("Unknown target detector id: " + id);
}

std::shared_ptr<ICameraModel> createCameraModel(const std::string &id) {
    if (id == "pinhole") {
        return std::make_shared<models::PinholeModel>();
    }
    if (id == "pinhole_k") {
        return std::make_shared<models::PinholeKModel>();
    }
    if (id == "brown_conrady") {
        return std::make_shared<models::BrownConradyModel>();
    }
    if (id == "brown_conrady_thin_prism") {
        return std::make_shared<models::BrownConradyThinPrismModel>();
    }
    if (id == "pinhole_radtan_dual") {
        return std::make_shared<models::PinholeRadTanDualModel>();
    }
    if (id == "radial_poly_cam") {
        return std::make_shared<models::RadialPolyCamModel>();
    }
    if (id == "kannala_brandt_fisheye") {
        return std::make_shared<models::KannalaBrandtFisheyeModel>();
    }
    if (id == "opencv_fisheye") {
        return std::make_shared<models::OpenCVFisheyeModel>();
    }
    if (id == "division_distortion") {
        return std::make_shared<models::DivisionDistortionModel>();
    }
    if (id == "pinhole_radial_symmetric") {
        return std::make_shared<models::PinholeSymmetricRadialPolyModel>();
    }
    if (id == "omni") {
        return std::make_shared<models::UnifiedOmniCamModel>();
    }
    if (id == "double_sphere") {
        return std::make_shared<models::DoubleSphereCamModel>();
    }
    if (id == "eucm") {
        return std::make_shared<models::ExtendedUnifiedCamModel>();
    }
    if (id == "scaramuzza_ocam") {
        return std::make_shared<models::ScaramuzzaOCamModel>();
    }
    if (id == "rational_function") {
        return std::make_shared<models::RationalFunctionModel>();
    }
    if (id == "generic_bspline") {
        return std::make_shared<models::GenericBSplineModel>();
    }
    throw std::invalid_argument("Unknown camera model id: " + id);
}

std::shared_ptr<ISolverBackend> createSolverBackend(const std::string &id) {
    if (id == "ceres") {
        return std::make_shared<solvers::CeresSolver>();
    }
    throw std::invalid_argument("Unknown solver backend id: " + id);
}

std::shared_ptr<IEepromLayout> createEepromLayout(const std::string &id) {
    if (id == "basic_v1") {
        return std::make_shared<eeprom::BasicEepromLayout>();
    }
    if (id == "intrinsic_crc32_v1") {
        return std::make_shared<eeprom::PackedIntrinsicEepromLayout>();
    }
    throw std::invalid_argument("Unknown EEPROM layout id: " + id);
}

} // namespace calib::core
