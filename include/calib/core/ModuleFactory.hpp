/**
 * @file ModuleFactory.hpp
 * @brief Central registry: construct target detectors, camera models, solvers, and EEPROM layouts
 * by string id.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "calib/core/interfaces/ICameraModel.hpp"
#include "calib/core/interfaces/IEepromLayout.hpp"
#include "calib/core/interfaces/ISolverBackend.hpp"
#include "calib/core/interfaces/ITargetDetector.hpp"

#include "calib/core/CalibrationRunConfig.hpp"

namespace calib::core {

/** Geometry and layout options passed when creating a target detector (rows/cols, tag sizes, etc.).
 */
struct TargetFactoryOptions {
    int rows{6};
    int cols{9};
    float squareSizeMeters{0.025F};
    float markerSizeMeters{0.0175F};
    float tagSizeMeters{0.025F};
    float tagSpacingMeters{0.00625F};
    int aprilTagLayoutColumns{20};
    int aprilTagLayoutRows{0};
    float doEWavelengthUm{0.6328F};
    float doEPeriodXUm{43.9F};
    float doEPeriodYUm{43.9F};
};

/** Ids compiled into this build (for --list-* and validation). */
std::vector<std::string> availableTargetIds();
std::vector<std::string> availableCameraModelIds();
std::vector<std::string> availableSolverIds();
std::vector<std::string> availableEepromLayoutIds();

/** @throws std::invalid_argument if @p id is unknown. Uses default run config for pipeline gates.
 */
std::shared_ptr<ITargetDetector> createTargetDetector(const std::string &id,
                                                      const TargetFactoryOptions &options);

/**
 * @param runConfig Checkerboard geometry gates and circular CLAHE coordination come from
 *        @c runConfig.pipeline (see @c docs/configuration_layers.md).
 * @throws std::invalid_argument if @p id is unknown.
 */
std::shared_ptr<ITargetDetector> createTargetDetector(const std::string &id,
                                                      const TargetFactoryOptions &options,
                                                      const CalibrationRunConfig &runConfig);
std::shared_ptr<ICameraModel> createCameraModel(const std::string &id);
std::shared_ptr<ISolverBackend> createSolverBackend(const std::string &id);
std::shared_ptr<IEepromLayout> createEepromLayout(const std::string &id);

} // namespace calib::core
