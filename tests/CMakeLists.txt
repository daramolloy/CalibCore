# Unit tests, model reliability checks, and application integration (see app_integration_tests.sh).
add_executable(calib_core_smoke_test
    test_core_smoke.cpp
)

target_link_libraries(calib_core_smoke_test
    PRIVATE
        calib-core
        calib-models
)

add_test(NAME calib_core_smoke_test COMMAND calib_core_smoke_test)

add_executable(calib_calibration_run_config_test
    test_calibration_run_config.cpp
)
target_link_libraries(calib_calibration_run_config_test
    PRIVATE
        calib-core
)
add_test(NAME calib_calibration_run_config_test COMMAND calib_calibration_run_config_test)

add_executable(calib_frame_quality_filter_test
    test_frame_quality_filter.cpp
)
target_link_libraries(calib_frame_quality_filter_test
    PRIVATE
        calib-core
)
add_test(NAME calib_frame_quality_filter_test COMMAND calib_frame_quality_filter_test)

add_executable(calib_detection_hull_coverage_test
    test_detection_hull_coverage.cpp
)
target_link_libraries(calib_detection_hull_coverage_test
    PRIVATE
        calib-core
)
add_test(NAME calib_detection_hull_coverage_test COMMAND calib_detection_hull_coverage_test)

add_executable(calib_reprojection_metrics_test
    test_reprojection_metrics.cpp
)
target_link_libraries(calib_reprojection_metrics_test
    PRIVATE
        calib-core
        calib-models
)
add_test(NAME calib_reprojection_metrics_test COMMAND calib_reprojection_metrics_test)

add_executable(calib_module_factory_test
    test_module_factory.cpp
)
target_link_libraries(calib_module_factory_test
    PRIVATE
        calib-core
        calib-targets
        calib-models
        calib-solvers
        calib-eeprom
)
add_test(NAME calib_module_factory_test COMMAND calib_module_factory_test)

add_executable(calib_eeprom_test
    test_eeprom.cpp
)
target_link_libraries(calib_eeprom_test
    PRIVATE
        calib-eeprom
)
add_test(NAME calib_eeprom_test COMMAND calib_eeprom_test)

add_executable(calib_orchestrator_test
    test_orchestrator.cpp
)
target_link_libraries(calib_orchestrator_test
    PRIVATE
        calib-core
)
add_test(NAME calib_orchestrator_test COMMAND calib_orchestrator_test)

add_executable(calib_targets_test
    test_targets.cpp
)
target_link_libraries(calib_targets_test
    PRIVATE
        calib-targets
)
add_test(NAME calib_targets_test COMMAND calib_targets_test)

add_executable(calib_ceres_solver_test
    test_ceres_solver.cpp
)
target_link_libraries(calib_ceres_solver_test
    PRIVATE
        calib-solvers
)
add_test(NAME calib_ceres_solver_test COMMAND calib_ceres_solver_test)

add_executable(calib_model_reliability_test
    test_model_reliability.cpp
)
target_link_libraries(calib_model_reliability_test
    PRIVATE
        calib-core
        calib-targets
        calib-models
        calib-solvers
        calib-eeprom
)
add_test(NAME calib_model_reliability_test COMMAND calib_model_reliability_test)

add_executable(calib_models_extended_test
    test_models_extended.cpp
)
target_link_libraries(calib_models_extended_test
    PRIVATE
        calib-core
        calib-targets
        calib-models
        calib-solvers
        calib-eeprom
)
add_test(NAME calib_models_extended_test COMMAND calib_models_extended_test)
