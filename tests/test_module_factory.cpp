/**
 * @file test_module_factory.cpp
 * @brief Registry: expected id lists, successful construction per module, invalid id throws.
 */
#include <cassert>
#include <stdexcept>

#include "calib/core/ModuleFactory.hpp"

int main() {
    using namespace calib::core;

    const auto targetIds = availableTargetIds();
    assert(targetIds.size() == 7);
    assert(targetIds[0] == "checkerboard");
    assert(targetIds[1] == "charuco");
    assert(targetIds[2] == "apriltag");
    assert(targetIds[3] == "circular");
    assert(targetIds[4] == "asymmetric_circles");
    assert(targetIds[5] == "aruco_grid");
    assert(targetIds[6] == "doe");

    const auto modelIds = availableCameraModelIds();
    assert(modelIds.size() == 16);
    assert(modelIds[0] == "pinhole");
    assert(modelIds[1] == "pinhole_k");
    assert(modelIds[2] == "brown_conrady");
    assert(modelIds[3] == "brown_conrady_thin_prism");
    assert(modelIds[4] == "pinhole_radtan_dual");
    assert(modelIds[5] == "radial_poly_cam");
    assert(modelIds[6] == "kannala_brandt_fisheye");
    assert(modelIds[7] == "opencv_fisheye");
    assert(modelIds[8] == "division_distortion");
    assert(modelIds[9] == "pinhole_radial_symmetric");
    assert(modelIds[10] == "omni");
    assert(modelIds[11] == "double_sphere");
    assert(modelIds[12] == "eucm");
    assert(modelIds[13] == "scaramuzza_ocam");
    assert(modelIds[14] == "rational_function");
    assert(modelIds[15] == "generic_bspline");

    const auto solverIds = availableSolverIds();
    assert(solverIds.size() == 1);
    assert(solverIds[0] == "ceres");

    const auto eepromIds = availableEepromLayoutIds();
    assert(eepromIds.size() == 2);
    assert(eepromIds[0] == "basic_v1");
    assert(eepromIds[1] == "intrinsic_crc32_v1");

    TargetFactoryOptions targetOptions{};
    auto checkerboard = createTargetDetector("checkerboard", targetOptions);
    auto charuco = createTargetDetector("charuco", targetOptions);
    auto apriltag = createTargetDetector("apriltag", targetOptions);
    auto circular = createTargetDetector("circular", targetOptions);
    auto asymmetricCircles = createTargetDetector("asymmetric_circles", targetOptions);
    auto arucoGrid = createTargetDetector("aruco_grid", targetOptions);
    auto doe = createTargetDetector("doe", targetOptions);
    assert(checkerboard && charuco && apriltag && circular && asymmetricCircles && arucoGrid &&
           doe);
    assert(std::string(checkerboard->id()) == "checkerboard");
    assert(std::string(charuco->id()) == "charuco");
    assert(std::string(apriltag->id()) == "apriltag");
    assert(std::string(circular->id()) == "circular");
    assert(std::string(asymmetricCircles->id()) == "asymmetric_circles");
    assert(std::string(arucoGrid->id()) == "aruco_grid");
    assert(std::string(doe->id()) == "doe");

    auto cameraPinhole = createCameraModel("pinhole");
    auto cameraPinholeK = createCameraModel("pinhole_k");
    auto cameraBrown = createCameraModel("brown_conrady");
    auto cameraBrownThinPrism = createCameraModel("brown_conrady_thin_prism");
    auto camera = createCameraModel("pinhole_radtan_dual");
    auto cameraRadial = createCameraModel("radial_poly_cam");
    auto cameraKb = createCameraModel("kannala_brandt_fisheye");
    auto cameraOpencvFisheye = createCameraModel("opencv_fisheye");
    auto cameraDiv = createCameraModel("division_distortion");
    auto cameraRadSym = createCameraModel("pinhole_radial_symmetric");
    auto cameraOmni = createCameraModel("omni");
    auto cameraDoubleSphere = createCameraModel("double_sphere");
    auto cameraEucm = createCameraModel("eucm");
    auto cameraScaramuzza = createCameraModel("scaramuzza_ocam");
    auto cameraRational = createCameraModel("rational_function");
    auto cameraBspline = createCameraModel("generic_bspline");
    auto solver = createSolverBackend("ceres");
    auto eeprom = createEepromLayout("basic_v1");
    auto eepromPacked = createEepromLayout("intrinsic_crc32_v1");
    assert(cameraPinhole && cameraPinholeK && cameraBrown && cameraBrownThinPrism && camera &&
           cameraRadial && cameraKb && cameraOpencvFisheye && cameraDiv && cameraRadSym &&
           cameraOmni && cameraDoubleSphere && cameraEucm && cameraScaramuzza && cameraRational &&
           cameraBspline && solver && eeprom && eepromPacked);

    bool threw = false;
    try {
        (void)createTargetDetector("nope", targetOptions);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);

    threw = false;
    try {
        (void)createCameraModel("nope");
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);

    threw = false;
    try {
        (void)createSolverBackend("nope");
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);

    threw = false;
    try {
        (void)createEepromLayout("nope");
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);

    return 0;
}
