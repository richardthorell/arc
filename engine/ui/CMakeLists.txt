arc_add_module(NAME arc-ui TYPE STATIC DEPS arc-render NO_TESTS)

if(BUILD_TESTING AND ARC_BUILD_ENGINE_TESTS)
    add_subdirectory(tests)
endif()
