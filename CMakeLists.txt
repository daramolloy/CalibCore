# CalibCore: modular intrinsic calibration (OpenCV targets + Ceres solver).
cmake_minimum_required(VERSION 3.25)

project(CalibCore
    VERSION 0.1.0
    DESCRIPTION "Modular intrinsic camera calibration framework"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CALIBCORE_BUILD_TESTS "Build tests" ON)
option(CALIBCORE_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
option(CALIBCORE_ENABLE_SANITIZERS "Enable Address/Undefined sanitizers" OFF)
option(CALIBCORE_ENABLE_CLANG_TIDY "Enable clang-tidy during build" OFF)

find_package(OpenCV QUIET CONFIG COMPONENTS core calib3d imgcodecs imgproc aruco)
if(NOT OpenCV_FOUND)
    find_package(OpenCV REQUIRED COMPONENTS core calib3d imgcodecs imgproc aruco)
endif()

find_package(Ceres QUIET CONFIG)
if(NOT Ceres_FOUND)
    find_package(Ceres REQUIRED)
endif()

set(CALIBCORE_OPENCV_LINK_LIBS)
if(TARGET OpenCV::opencv_core)
    list(APPEND CALIBCORE_OPENCV_LINK_LIBS
        OpenCV::opencv_core
        OpenCV::opencv_calib3d
        OpenCV::opencv_imgcodecs
        OpenCV::opencv_imgproc
        OpenCV::opencv_aruco
    )
elseif(TARGET opencv_core)
    list(APPEND CALIBCORE_OPENCV_LINK_LIBS
        opencv_core
        opencv_calib3d
        opencv_imgcodecs
        opencv_imgproc
        opencv_aruco
    )
else()
    list(APPEND CALIBCORE_OPENCV_LINK_LIBS ${OpenCV_LIBS})
endif()

if(TARGET Ceres::ceres)
    set(CALIBCORE_CERES_TARGET Ceres::ceres)
elseif(TARGET ceres)
    set(CALIBCORE_CERES_TARGET ceres)
else()
    message(FATAL_ERROR "Could not determine Ceres target to link.")
endif()

add_library(calibcore-project-options INTERFACE)
target_compile_features(calibcore-project-options INTERFACE cxx_std_20)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(calibcore-project-options INTERFACE -Wall -Wextra -Wpedantic)
    if(CALIBCORE_WARNINGS_AS_ERRORS)
        target_compile_options(calibcore-project-options INTERFACE -Werror)
    endif()

    if(CALIBCORE_ENABLE_SANITIZERS)
        target_compile_options(calibcore-project-options INTERFACE
            -fsanitize=address
            -fsanitize=undefined
            -fno-omit-frame-pointer
        )
        target_link_options(calibcore-project-options INTERFACE
            -fsanitize=address
            -fsanitize=undefined
        )
    endif()
endif()

if(CALIBCORE_ENABLE_CLANG_TIDY)
    find_program(CALIBCORE_CLANG_TIDY_BIN NAMES clang-tidy)
    if(NOT CALIBCORE_CLANG_TIDY_BIN)
        message(FATAL_ERROR "CALIBCORE_ENABLE_CLANG_TIDY=ON but clang-tidy was not found.")
    endif()
    set(CMAKE_CXX_CLANG_TIDY
        ${CALIBCORE_CLANG_TIDY_BIN}
        -p=${CMAKE_BINARY_DIR}
    )
endif()

add_library(calib-core
    src/core/CalibrationOrchestrator.cpp
    src/core/CalibrationRunConfig.cpp
    src/core/DetectionPipeline.cpp
    src/core/FrameQualityFilter.cpp
    src/core/Logging.cpp
    src/core/ModuleFactory.cpp
    src/core/ReprojectionMetrics.cpp
)
target_include_directories(calib-core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(calib-core
    PUBLIC
        calibcore-project-options
        ${CALIBCORE_OPENCV_LINK_LIBS}
)

add_library(calib-targets
    src/targets/CheckerboardTargetDetector.cpp
    src/targets/CharucoTargetDetector.cpp
    src/targets/AprilTagTargetDetector.cpp
    src/targets/CircularGridTargetDetector.cpp
    src/targets/AsymmetricCircleGridTargetDetector.cpp
    src/targets/ArucoGridTargetDetector.cpp
    src/targets/DoETargetDetector.cpp
)
target_include_directories(calib-targets
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(calib-targets
    PUBLIC
        calib-core
        ${CALIBCORE_OPENCV_LINK_LIBS}
)

add_library(calib-models
    src/models/PinholeModel.cpp
    src/models/PinholeKModel.cpp
    src/models/BrownConradyModel.cpp
    src/models/BrownConradyThinPrismModel.cpp
    src/models/PinholeRadTanDualModel.cpp
    src/models/RadialPolyCamModel.cpp
    src/models/KannalaBrandtFisheyeModel.cpp
    src/models/OpenCVFisheyeModel.cpp
    src/models/DivisionDistortionModel.cpp
    src/models/PinholeSymmetricRadialPolyModel.cpp
    src/models/UnifiedOmniCamModel.cpp
    src/models/DoubleSphereCamModel.cpp
    src/models/ExtendedUnifiedCamModel.cpp
    src/models/ScaramuzzaOCamModel.cpp
    src/models/RationalFunctionModel.cpp
    src/models/GenericBSplineModel.cpp
)
target_include_directories(calib-models
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(calib-models
    PUBLIC
        calib-core
        calibcore-project-options
)

add_library(calib-solvers
    src/solvers/CeresSolver.cpp
    src/solvers/CeresSolverOptionsWire.cpp
)
target_include_directories(calib-solvers
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(calib-solvers
    PUBLIC
        calib-core
        calib-models
        ${CALIBCORE_OPENCV_LINK_LIBS}
        ${CALIBCORE_CERES_TARGET}
)

add_library(calib-eeprom
    src/eeprom/BasicEepromLayout.cpp
    src/eeprom/Crc32.cpp
    src/eeprom/PackedIntrinsicEepromLayout.cpp
)
target_include_directories(calib-eeprom
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(calib-eeprom
    PUBLIC
        calib-core
        calibcore-project-options
)

add_executable(CalibCore
    apps/CalibCore/main.cpp
    apps/CalibCore/CalibrationVisualization.cpp
    apps/CalibCore/AppShared.cpp
)
target_include_directories(CalibCore
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/apps/CalibCore
)
target_link_libraries(CalibCore
    PRIVATE
        calib-core
        calib-targets
        calib-models
        calib-solvers
        calib-eeprom
)
target_compile_definitions(CalibCore
    PRIVATE
        "CALIBCORE_VERSION_STRING=\"${PROJECT_VERSION}\""
)

# ---- Python rendering bridge (ctypes, no pybind11 needed) ----------------
# Builds libcalib_render.so which is loaded by scripts/calib_render.py.
# Requires position-independent code for the static libs it depends on.
set_property(TARGET calib-core    PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET calib-models  PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET calib-eeprom  PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET calib-targets PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET calib-solvers PROPERTY POSITION_INDEPENDENT_CODE ON)

add_library(calib-render SHARED
    bindings/calib_render.cpp
)
target_include_directories(calib-render
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/bindings
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(calib-render
    PRIVATE
        calib-core
        calib-models
        calib-targets
        calib-solvers
        calib-eeprom
        ${CALIBCORE_OPENCV_LINK_LIBS}
        ${CALIBCORE_CERES_TARGET}
        calibcore-project-options
)
# Strip the default "lib" prefix so ctypes can find it as "calib_render.so".
set_target_properties(calib-render PROPERTIES
    PREFIX ""
    OUTPUT_NAME "calib_render"
)

if(CALIBCORE_BUILD_TESTS)
    include(CTest)
    enable_testing()
    add_subdirectory(tests)
endif()
