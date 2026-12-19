cmake_minimum_required(VERSION 3.20)
project(arc_editor_host_tests LANGUAGES CXX)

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
list(FILTER TEST_SOURCES EXCLUDE REGEX "game_module_fixture_.*\\.cpp$")
if(NOT WIN32)
  list(FILTER TEST_SOURCES EXCLUDE REGEX "/windows/")
endif()

add_library(arc_test_game_module_v1 MODULE game_module_fixture_v1.cpp)
add_library(arc_test_game_module_v2 MODULE game_module_fixture_v2.cpp)
add_library(arc_test_game_module_v3 MODULE game_module_fixture_v3.cpp)
add_library(arc_test_game_module_v4 MODULE game_module_fixture_v4.cpp)
add_library(arc_test_game_module_system MODULE game_module_fixture_system.cpp)
add_library(arc_test_game_module_invalid_system MODULE game_module_fixture_invalid_system.cpp)
add_library(arc_test_game_module_access MODULE game_module_fixture_access.cpp)
add_library(arc_test_game_module_invalid_access MODULE game_module_fixture_invalid_access.cpp)
add_library(arc_test_game_module_access_violation MODULE game_module_fixture_access_violation.cpp)
add_library(arc_test_game_module_input MODULE game_module_fixture_input.cpp)
add_library(arc_test_game_module_lifecycle MODULE game_module_fixture_lifecycle.cpp)
add_library(arc_test_game_module_invalid_lifecycle MODULE game_module_fixture_invalid_lifecycle.cpp)
add_library(arc_test_game_module_rejected MODULE game_module_fixture_rejected.cpp)
foreach(module_target IN ITEMS arc_test_game_module_v1 arc_test_game_module_v2 arc_test_game_module_v3
                               arc_test_game_module_v4 arc_test_game_module_system arc_test_game_module_invalid_system
                               arc_test_game_module_access arc_test_game_module_invalid_access
                               arc_test_game_module_access_violation arc_test_game_module_input
                               arc_test_game_module_lifecycle arc_test_game_module_invalid_lifecycle
                               arc_test_game_module_rejected)
  arc_configure_first_party_target(${module_target})
  target_link_libraries(${module_target} PRIVATE arc-project)
  set_target_properties(${module_target} PROPERTIES PREFIX "")
endforeach()
target_link_libraries(arc_test_game_module_system PRIVATE arc-scene)

add_executable(arc_editor_host_tests ${TEST_SOURCES})
arc_configure_first_party_target(arc_editor_host_tests)
if(MSVC)
  target_compile_options(arc_editor_host_tests PRIVATE /bigobj)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # Some validation cases intentionally iterate a temporary initializer list of
  # camera snapshots by value. Keep GCC's copy diagnostic visible but non-fatal.
  target_compile_options(arc_editor_host_tests PRIVATE -Wno-error=range-loop-construct)
endif()
target_link_libraries(arc_editor_host_tests PRIVATE arc-editor-host arc-third-party-json Catch2::Catch2WithMain)
target_compile_definitions(arc_editor_host_tests PRIVATE "ARC_SOURCE_ROOT=\"${CMAKE_SOURCE_DIR}\"")
target_compile_definitions(arc_editor_host_tests PRIVATE
  "ARC_TEST_GAME_MODULE_V1=\"$<TARGET_FILE:arc_test_game_module_v1>\""
  "ARC_TEST_GAME_MODULE_V2=\"$<TARGET_FILE:arc_test_game_module_v2>\""
  "ARC_TEST_GAME_MODULE_V3=\"$<TARGET_FILE:arc_test_game_module_v3>\""
  "ARC_TEST_GAME_MODULE_V4=\"$<TARGET_FILE:arc_test_game_module_v4>\""
  "ARC_TEST_GAME_MODULE_SYSTEM=\"$<TARGET_FILE:arc_test_game_module_system>\""
  "ARC_TEST_GAME_MODULE_INVALID_SYSTEM=\"$<TARGET_FILE:arc_test_game_module_invalid_system>\""
  "ARC_TEST_GAME_MODULE_ACCESS=\"$<TARGET_FILE:arc_test_game_module_access>\""
  "ARC_TEST_GAME_MODULE_INVALID_ACCESS=\"$<TARGET_FILE:arc_test_game_module_invalid_access>\""
  "ARC_TEST_GAME_MODULE_ACCESS_VIOLATION=\"$<TARGET_FILE:arc_test_game_module_access_violation>\""
  "ARC_TEST_GAME_MODULE_INPUT=\"$<TARGET_FILE:arc_test_game_module_input>\""
  "ARC_TEST_GAME_MODULE_LIFECYCLE=\"$<TARGET_FILE:arc_test_game_module_lifecycle>\""
  "ARC_TEST_GAME_MODULE_INVALID_LIFECYCLE=\"$<TARGET_FILE:arc_test_game_module_invalid_lifecycle>\""
  "ARC_TEST_GAME_MODULE_REJECTED=\"$<TARGET_FILE:arc_test_game_module_rejected>\"")
add_dependencies(arc_editor_host_tests arc_test_game_module_v1 arc_test_game_module_v2 arc_test_game_module_v3
                 arc_test_game_module_v4 arc_test_game_module_system arc_test_game_module_invalid_system
                 arc_test_game_module_access arc_test_game_module_invalid_access
                 arc_test_game_module_access_violation arc_test_game_module_input arc_test_game_module_lifecycle
                 arc_test_game_module_invalid_lifecycle arc_test_game_module_rejected)
if(TARGET arc_host_process)
  add_dependencies(arc_editor_host_tests arc_host_process)
  target_compile_definitions(arc_editor_host_tests PRIVATE "ARC_HOST_PROCESS_PATH=\"$<TARGET_FILE:arc_host_process>\"")
endif()

include(Catch)
catch_discover_tests(arc_editor_host_tests)

add_executable(arc_offline_editor_acceptance "${CMAKE_SOURCE_DIR}/tools/offline_editor_acceptance/main.cpp")
arc_configure_first_party_target(arc_offline_editor_acceptance)
target_link_libraries(arc_offline_editor_acceptance PRIVATE arc-editor-host)
