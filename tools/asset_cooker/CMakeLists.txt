add_executable(arc-cook
    main.cpp
    material_processor.cpp
)
arc_configure_first_party_target(arc-cook)

target_compile_features(arc-cook PRIVATE cxx_std_20)
target_link_libraries(arc-cook
    PRIVATE
        arc-assets
        arc-persistence
        arc-project
        arc-render
        arc-render-tools
        arc-scene
        arc-physics
        arc-third-party-json
)

set_target_properties(arc-cook PROPERTIES FOLDER "Tools")
install(TARGETS arc-cook
    RUNTIME DESTINATION bin
    COMPONENT tools)

add_executable(arc-scene-inspect scene_inspect.cpp scene_collision.cpp)
arc_configure_first_party_target(arc-scene-inspect)
target_compile_features(arc-scene-inspect PRIVATE cxx_std_20)
target_link_libraries(arc-scene-inspect PRIVATE arc-render arc-scene arc-persistence arc-third-party-json)
set_target_properties(arc-scene-inspect PROPERTIES FOLDER "Tools")
install(TARGETS arc-scene-inspect RUNTIME DESTINATION bin COMPONENT tools)

if(BUILD_TESTING)
    add_test(NAME arc-collision-cook
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/collision_cook.py"
            $<TARGET_FILE:arc-cook> "${CMAKE_CURRENT_BINARY_DIR}/collision")
    set_tests_properties(arc-collision-cook PROPERTIES LABELS "integration;assets;physics;cook" TIMEOUT 900)
    if(ARC_THIRD_PARTY_UFBX_AVAILABLE)
        add_test(NAME arc-scene-collision-extract
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/scene_collision.py"
                $<TARGET_FILE:arc-scene-inspect> "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/scene-collision")
        set_tests_properties(arc-scene-collision-extract PROPERTIES LABELS "integration;assets;physics" TIMEOUT 180)
        add_test(NAME arc-conventional-mesh-cook
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/conventional_mesh_cook.py"
                $<TARGET_FILE:arc-cook> "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/conventional-mesh")
        set_tests_properties(arc-conventional-mesh-cook PROPERTIES LABELS "integration;assets;cook" TIMEOUT 900)
    endif()
    add_test(NAME arc-collision-cook
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/collision_cook.py"
            $<TARGET_FILE:arc-cook> "${CMAKE_CURRENT_BINARY_DIR}/collision")
    set_tests_properties(arc-collision-cook PROPERTIES LABELS "integration;assets;physics;cook" TIMEOUT 900)
    add_test(NAME arc-light-shaping-cook
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/light_shaping_cook.py"
            $<TARGET_FILE:arc-cook> "${CMAKE_CURRENT_BINARY_DIR}/light-shaping")
    set_tests_properties(arc-light-shaping-cook PROPERTIES LABELS "integration;assets;lighting;cook" TIMEOUT 900)
    add_executable(arc_cook_material_shader_dependency_tests
        tests/material_shader_dependency_tests.cpp
    )
    arc_configure_first_party_target(arc_cook_material_shader_dependency_tests)
    target_compile_features(arc_cook_material_shader_dependency_tests PRIVATE cxx_std_20)
    target_link_libraries(arc_cook_material_shader_dependency_tests
        PRIVATE arc-assets arc-render arc-render-tools Catch2::Catch2WithMain
    )
    add_test(NAME arc-cook-material-shader-dependency COMMAND arc_cook_material_shader_dependency_tests)
    set_tests_properties(arc-cook-material-shader-dependency PROPERTIES LABELS "unit;assets;materials")

    add_executable(arc-android-device-smoke-verify
        tests/android_device_smoke_verify.cpp)
    arc_configure_first_party_target(arc-android-device-smoke-verify)
    target_compile_features(arc-android-device-smoke-verify PRIVATE cxx_std_20)
    target_link_libraries(arc-android-device-smoke-verify PRIVATE
        arc-assets arc-render arc-scene)
    set_target_properties(arc-android-device-smoke-verify PROPERTIES FOLDER "Tools")

    add_test(
        NAME arc-android-device-smoke
        COMMAND "${CMAKE_COMMAND}"
            -DARC_COOK=$<TARGET_FILE:arc-cook>
            -DARC_PROJECT_TOOL=$<TARGET_FILE:arc-project-cli>
            -DARC_DEVICE_SMOKE_VERIFY=$<TARGET_FILE:arc-android-device-smoke-verify>
            -DARC_SOURCE_ROOT=${CMAKE_SOURCE_DIR}
            -DARC_TEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/android-device-smoke
            -DARC_DEVICE_SMOKE_TIMEOUT=360
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/android_device_smoke.cmake")
    set_tests_properties(arc-android-device-smoke PROPERTIES
        LABELS "integration;assets;android;packaging"
        TIMEOUT 1200
        RESOURCE_LOCK arc_android_device_smoke)

    if(ARC_ENABLE_COVERAGE)
        set(ARC_COOK_COLD_TIMEOUT 360)
        set(ARC_COOK_WARM_TIMEOUT 180)
        set(ARC_COOK_PACKAGE_TIMEOUT 240)
        set(ARC_COOK_VERIFY_TIMEOUT 120)
    else()
        set(ARC_COOK_COLD_TIMEOUT 180)
        set(ARC_COOK_WARM_TIMEOUT 90)
        set(ARC_COOK_PACKAGE_TIMEOUT 120)
        set(ARC_COOK_VERIFY_TIMEOUT 60)
    endif()

    add_test(
        NAME arc-cook-clean-checkout
        COMMAND "${CMAKE_COMMAND}"
            -DARC_COOK=$<TARGET_FILE:arc-cook>
            -DARC_SOURCE_ROOT=${CMAKE_SOURCE_DIR}
            -DARC_TEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/clean-checkout
            -DARC_COOK_COLD_TIMEOUT=${ARC_COOK_COLD_TIMEOUT}
            -DARC_COOK_WARM_TIMEOUT=${ARC_COOK_WARM_TIMEOUT}
            -DARC_COOK_PACKAGE_TIMEOUT=${ARC_COOK_PACKAGE_TIMEOUT}
            -DARC_COOK_VERIFY_TIMEOUT=${ARC_COOK_VERIFY_TIMEOUT}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/clean_checkout.cmake
    )
    set_tests_properties(arc-cook-clean-checkout PROPERTIES
        LABELS "integration;assets;persistence"
        TIMEOUT 900
    )

    add_executable(arc-materials-baseline-package-verify
        tests/materials_baseline_package_verify.cpp)
    arc_configure_first_party_target(arc-materials-baseline-package-verify)
    target_compile_features(arc-materials-baseline-package-verify PRIVATE cxx_std_20)
    target_link_libraries(arc-materials-baseline-package-verify PRIVATE
        arc-assets
        arc-render-tools
        arc-third-party-json)
    set_target_properties(arc-materials-baseline-package-verify PROPERTIES FOLDER "Tools")

    add_test(
        NAME arc-materials-baseline-cook
        COMMAND "${CMAKE_COMMAND}"
            -DARC_COOK=$<TARGET_FILE:arc-cook>
            -DARC_MATERIALS_VERIFY=$<TARGET_FILE:arc-materials-baseline-package-verify>
            -DARC_SOURCE_ROOT=${CMAKE_SOURCE_DIR}
            -DARC_TEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/materials-baseline
            -DARC_BASELINE_TIMEOUT=${ARC_COOK_COLD_TIMEOUT}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/materials_baseline_cook.cmake")
    set_tests_properties(arc-materials-baseline-cook PROPERTIES
        LABELS "integration;assets;materials;cook"
        TIMEOUT 1200
        RESOURCE_LOCK arc_materials_baseline_cook)

endif()
