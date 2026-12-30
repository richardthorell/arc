cmake_minimum_required(VERSION 3.20)
project(arc_render_vulkan_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CTest)
include(FetchContent)

if(NOT TARGET Catch2::Catch2WithMain)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.6.0
  )
  FetchContent_MakeAvailable(Catch2)
endif()

FetchContent_GetProperties(Catch2 SOURCE_DIR catch2_SOURCE_DIR)
list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")

file(GLOB_RECURSE TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_executable(arc_render_vulkan_tests
  ${TEST_SOURCES}
  ../src/vulkan_sky_constants.cpp
)
arc_configure_first_party_target(arc_render_vulkan_tests)
target_link_libraries(arc_render_vulkan_tests PRIVATE arc-render-vulkan Catch2::Catch2WithMain)
target_include_directories(arc_render_vulkan_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")

if(TARGET arc-render-tools)
  target_link_libraries(arc_render_vulkan_tests PRIVATE arc-render-tools)
  target_compile_definitions(arc_render_vulkan_tests PRIVATE ARC_CAPTURE_MATERIAL_COMPILER=1)
endif()

if(WIN32)
  target_link_libraries(arc_render_vulkan_tests PRIVATE user32)
  add_custom_command(
    TARGET arc_render_vulkan_tests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:arc-render-vulkan>"
            "$<TARGET_FILE_DIR:arc_render_vulkan_tests>"
    VERBATIM
  )
endif()

include(Catch)
# Catch2 returns 4 when a discovered test has only SKIP results (for example,
# allocation smoke tests on CI without a Vulkan adapter). Preserve that as a
# skipped CTest result instead of a false failure; assertion failures still fail.
catch_discover_tests(arc_render_vulkan_tests PROPERTIES SKIP_RETURN_CODE 4 TIMEOUT 120)
