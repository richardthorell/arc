cmake_minimum_required(VERSION 3.20)
project(Bistro LANGUAGES CXX)

# Android builds an independently packaged runtime module against the ARM64
# host shipped in the SDK. Do not import desktop ARC libraries into NDK.
if(ANDROID AND ARC_ANDROID_PROJECT_BUILD)
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AndroidRuntime.cmake")
  return()
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(arc_components Runtime Project Scene Physics EditorModuleSDK)
if(WIN32)
  list(APPEND arc_components PlatformWindows Vulkan)
endif()
find_package(ARC 0.1.0 EXACT CONFIG REQUIRED COMPONENTS ${arc_components})
unset(arc_components)

add_executable(BistroCameraCheck EXCLUDE_FROM_ALL tools/camera_check.cpp)
target_compile_features(BistroCameraCheck PRIVATE cxx_std_20)
target_include_directories(BistroCameraCheck PRIVATE Source/BistroRuntime)
target_link_libraries(BistroCameraCheck PRIVATE ARC::Scene)

set(bistro_generated "${CMAKE_CURRENT_BINARY_DIR}/generated/bistro")
add_custom_command(OUTPUT "${bistro_generated}/BistroBenchmarkData.h"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_benchmark_data.py"
    --project "${CMAKE_CURRENT_SOURCE_DIR}" --output "${bistro_generated}/BistroBenchmarkData.h"
  DEPENDS tools/embed_benchmark_data.py Authoring/Bookmarks.json Authoring/BenchmarkRoute.json Authoring/Walkthrough.json
  VERBATIM)
add_custom_command(
  OUTPUT "${bistro_generated}/BistroData.h" "${bistro_generated}/BistroFont.cpp"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_game_data.py"
    --project "${CMAKE_CURRENT_SOURCE_DIR}" --output "${bistro_generated}"
  DEPENDS tools/embed_game_data.py Config/Player.json Config/Input.json Content/Fonts/NotoSans.ttf
  VERBATIM)
add_library(BistroRuntime STATIC Source/BistroRuntime/Runtime.cpp Source/BistroRuntime/Walkthrough.cpp
  Source/BistroRuntime/Benchmark.cpp "${bistro_generated}/BistroBenchmarkData.h" "${bistro_generated}/BistroFont.cpp")
target_compile_features(BistroRuntime PUBLIC cxx_std_20)
target_link_libraries(BistroRuntime PUBLIC ARC::Runtime ARC::Scene ARC::Project)
target_include_directories(BistroRuntime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Source/BistroRuntime"
  PRIVATE "${bistro_generated}")
add_executable(BistroWalkthroughCheck EXCLUDE_FROM_ALL tools/walkthrough_check.cpp)
target_compile_features(BistroWalkthroughCheck PRIVATE cxx_std_20)
target_link_libraries(BistroWalkthroughCheck PRIVATE BistroRuntime)
add_executable(BistroWalkingBenchmarkCheck EXCLUDE_FROM_ALL tools/walking_benchmark_check.cpp)
target_compile_features(BistroWalkingBenchmarkCheck PRIVATE cxx_std_20)
target_include_directories(BistroWalkingBenchmarkCheck PRIVATE "${bistro_generated}")
target_link_libraries(BistroWalkingBenchmarkCheck PRIVATE BistroRuntime)
add_executable(BistroCollisionCheck EXCLUDE_FROM_ALL tools/collision_check.cpp)
add_dependencies(BistroCollisionCheck BistroRuntime)
target_compile_features(BistroCollisionCheck PRIVATE cxx_std_20)
target_include_directories(BistroCollisionCheck PRIVATE "${bistro_generated}")
target_link_libraries(BistroCollisionCheck PRIVATE ARC::physics)
arc_generate_reflection(
  TARGET BistroRuntime
  NAMESPACE Bistro::generated
  COMPONENT_NAMESPACE Bistro
  HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/Source/BistroRuntime/Components.h")

add_library(BistroEditor MODULE Source/BistroEditor/Editor.cpp)
target_compile_features(BistroEditor PRIVATE cxx_std_20)
target_link_libraries(BistroEditor PRIVATE BistroRuntime ARC::EditorModuleSDK)

if(WIN32)
  # Explicitly opt in only for an editor-launched Development game. Normal
  # packaged/Shipping builds keep ARC::PlatformWindowsPackagedEntry unchanged.
  option(ARC_ENABLE_LIVE_PLAY_DEV "Attach game runtime to ARC Editor in Development" OFF)
  set(arc_windows_entry ARC::PlatformWindowsPackagedEntry)
  if(ARC_ENABLE_LIVE_PLAY_DEV)
    # Fail closed: an accidentally enabled Development bridge must never
    # be linked into a Shipping executable, even on multi-config generators.
    if(CMAKE_BUILD_TYPE STREQUAL "Shipping" OR "Shipping" IN_LIST CMAKE_CONFIGURATION_TYPES)
      message(FATAL_ERROR "ARC_ENABLE_LIVE_PLAY_DEV cannot be used with Shipping configurations")
    endif()
    if(NOT TARGET ARC::PlatformWindowsLivePlayEntry OR NOT TARGET ARC::LivePlayDev)
      message(FATAL_ERROR "ARC SDK has no Development Live Play entrypoint. Rebuild SDK with ARC_BUILD_LIVE_PLAY_DEV=ON")
    endif()
    set(arc_windows_entry ARC::PlatformWindowsLivePlayEntry)
  endif()
  add_executable(BistroGame WIN32 Source/BistroRuntime/Game.cpp)
  target_compile_definitions(BistroGame PRIVATE
    ARC_GAME_BUILD_CONFIGURATION="$<CONFIG>")
  target_link_libraries(BistroGame PRIVATE
    ${arc_windows_entry} BistroRuntime ARC::Project ARC::RenderVulkan)
  if(ARC_WORKFLOW_PROFILE)
    arc_register_runtime_output(TARGET BistroGame
      PROJECT_GUID "2a2e1d64-0256-4810-9c36-c33cf406871a" ENGINE_VERSION "0.1.0"
      PROFILE "${ARC_WORKFLOW_PROFILE}" RENDERER vulkan ROLE client
      LIBRARIES ARC::RenderVulkan
      NOTICES "${CMAKE_CURRENT_SOURCE_DIR}/Content/Fonts/OFL.txt"
        "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty/ATTRIBUTION.md"
        "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty/ORCA/LICENSE.txt"
        "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty/ORCA/README.txt"
        "${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty/ORCA/CHANGELOG.txt")
  endif()
  add_custom_command(TARGET BistroGame POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<TARGET_FILE:ARC::RenderVulkan>"
      "$<TARGET_FILE_DIR:BistroGame>"
    VERBATIM)
endif()

file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/arc-modules-$<CONFIG>.json" CONTENT
  "{\n  \"format\": \"arc-project-modules\",\n  \"formatVersion\": 1,\n  \"projectGuid\": \"2a2e1d64-0256-4810-9c36-c33cf406871a\",\n  \"engineVersion\": \"0.1.0\",\n  \"configuration\": \"$<CONFIG>\",\n  \"modules\": [{\"id\":\"Bistro.editor\",\"path\":\"$<TARGET_FILE:BistroEditor>\"}]\n}\n")
