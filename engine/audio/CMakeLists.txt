include("${CMAKE_CURRENT_LIST_DIR}/../../third_party/miniaudio.cmake")

arc_add_module(
    NAME arc-audio
    TYPE STATIC
    DEPS arc-math
)

target_link_libraries(arc-audio PRIVATE arc-third-party-miniaudio)

if(BUILD_TESTING)
    add_executable(arc-audio-foundation-tests
        test_support/foundation_tests.cpp
    )
    arc_configure_first_party_target(arc-audio-foundation-tests)
    target_compile_features(arc-audio-foundation-tests PRIVATE cxx_std_20)
    target_link_libraries(arc-audio-foundation-tests PRIVATE arc-audio)
    add_test(NAME arc-audio-foundation-tests COMMAND arc-audio-foundation-tests)

    add_executable(arc-audio-playback-tests test_support/playback_tests.cpp)
    arc_configure_first_party_target(arc-audio-playback-tests)
    target_compile_features(arc-audio-playback-tests PRIVATE cxx_std_20)
    target_link_libraries(arc-audio-playback-tests PRIVATE arc-audio)
    add_test(NAME arc-audio-playback-tests COMMAND arc-audio-playback-tests)

    add_executable(arc-audio-device-failure-tests test_support/device_failure_tests.cpp)
    arc_configure_first_party_target(arc-audio-device-failure-tests)
    target_compile_features(arc-audio-device-failure-tests PRIVATE cxx_std_20)
    target_include_directories(arc-audio-device-failure-tests PRIVATE src/common)
    target_link_libraries(arc-audio-device-failure-tests PRIVATE arc-audio arc-third-party-miniaudio)
    add_test(NAME arc-audio-device-failure-tests COMMAND arc-audio-device-failure-tests)
endif()
