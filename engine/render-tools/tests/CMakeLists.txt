file(GLOB_RECURSE TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_executable(arc_render_tools_tests ${TEST_SOURCES})
arc_configure_first_party_target(arc_render_tools_tests)
target_link_libraries(arc_render_tools_tests PRIVATE arc-render-tools Catch2::Catch2WithMain)

add_test(NAME arc_render_tools_tests COMMAND arc_render_tools_tests)

# A separate process controls its temporary root and doubles as a fake slangc,
# so directory ownership is deterministic and needs no installed shader tools.
add_executable(arc_slang_temporary_directory_tests
    ../test_support/slang_temporary_directory_tests.cpp)
arc_configure_first_party_target(arc_slang_temporary_directory_tests)
target_link_libraries(arc_slang_temporary_directory_tests PRIVATE arc-render-tools)
add_test(NAME arc-slang-temporary-directory COMMAND arc_slang_temporary_directory_tests)
