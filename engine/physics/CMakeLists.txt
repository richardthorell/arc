include(${CMAKE_CURRENT_LIST_DIR}/../../third_party/jolt.cmake)

arc_add_module(
    NAME arc-physics
    TYPE STATIC
    DEPS arc-math arc-core
)

# Jolt remains a private backend dependency. ARC consumers only see the
# engine-owned physics interfaces under engine/physics/inc.
target_link_libraries(arc-physics PRIVATE arc::third-party-jolt "$<BUILD_INTERFACE:arc-third-party-json>")

if(BUILD_TESTING)
    add_executable(arc-physics-foundation-tests
        test_support/foundation_tests.cpp
    )
    arc_configure_first_party_target(arc-physics-foundation-tests)
    target_compile_features(arc-physics-foundation-tests PRIVATE cxx_std_20)
    target_link_libraries(arc-physics-foundation-tests PRIVATE arc-physics)
    add_test(NAME arc-physics-foundation-tests COMMAND arc-physics-foundation-tests)
    add_executable(arc-physics-world-tests test_support/world_tests.cpp)
    arc_configure_first_party_target(arc-physics-world-tests)
    target_compile_features(arc-physics-world-tests PRIVATE cxx_std_20)
    target_link_libraries(arc-physics-world-tests PRIVATE arc-physics)
    add_test(NAME arc-physics-world-tests COMMAND arc-physics-world-tests)
endif()
