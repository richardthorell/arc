# Jolt Physics is a private implementation detail of arc-physics. Keep this
# target out of ARC public interfaces so Jolt types cannot leak into gameplay-
# facing APIs.
include(FetchContent)
include(GNUInstallDirs)

set(ARC_PINNED_JOLT_VERSION "v5.6.0" CACHE STRING
    "Exact Jolt Physics release used by ARC")

if(NOT TARGET arc-third-party-jolt)
    add_library(arc-third-party-jolt INTERFACE)
    add_library(arc::third-party-jolt ALIAS arc-third-party-jolt)
endif()

if(ARC_FETCH_THIRD_PARTY)
    set(JPH_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(JPH_USE_DX12 OFF CACHE BOOL "" FORCE)
    set(JPH_USE_VK OFF CACHE BOOL "" FORCE)
    set(JPH_USE_MTL OFF CACHE BOOL "" FORCE)
    set(JPH_USE_CPU_COMPUTE OFF CACHE BOOL "" FORCE)
    # ARC uses MSVC's DLL runtime; Jolt defaults to the incompatible static runtime.
    set(USE_STATIC_MSVC_RUNTIME_LIBRARY OFF CACHE BOOL "" FORCE)
    # UBSan instruments ARC's calls through Jolt virtual interfaces and needs
    # the library's typeinfo. Keep vptr checks enabled at this boundary.
    if(ARC_ENABLE_UNDEFINED_SANITIZER)
        set(CPP_RTTI_ENABLED ON CACHE BOOL "Enable Jolt typeinfo for ARC UBSan" FORCE)
    endif()
    set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        jolt
        GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git
        GIT_TAG ${ARC_PINNED_JOLT_VERSION}
        GIT_SHALLOW TRUE
        SOURCE_SUBDIR Build
    )
    FetchContent_MakeAvailable(jolt)

    if(NOT TARGET Jolt)
        message(FATAL_ERROR "Pinned Jolt ${ARC_PINNED_JOLT_VERSION} did not provide the expected Jolt target")
    endif()
    set_target_properties(Jolt PROPERTIES POSITION_INDEPENDENT_CODE ON)

    if(MSVC)
        target_compile_options(Jolt PRIVATE /W0)
    else()
        target_compile_options(Jolt PRIVATE -w)
    endif()

    # Static ARC physics consumers need the solver at final link, including SDK
    # projects. Its headers and compile definitions remain private to arc-physics.
    target_link_libraries(arc-third-party-jolt INTERFACE Jolt)
    set_target_properties(Jolt PROPERTIES EXPORT_NAME _JoltLibrary)
    install(TARGETS Jolt EXPORT ARCTargets
        ARCHIVE DESTINATION "lib/${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}/$<CONFIG>" COMPONENT sdk-private
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT sdk-private
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT sdk-private)
    configure_file("${jolt_SOURCE_DIR}/LICENSE" "${CMAKE_CURRENT_BINARY_DIR}/Jolt-LICENSE.txt" COPYONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/Jolt-LICENSE.txt" DESTINATION share/arc/licenses COMPONENT sdk-private)
    set_property(GLOBAL APPEND PROPERTY ARC_REQUIRED_RUNTIME_NOTICES "${CMAKE_CURRENT_BINARY_DIR}/Jolt-LICENSE.txt")
else()
    message(FATAL_ERROR "arc-physics requires Jolt and ARC_FETCH_THIRD_PARTY is OFF")
endif()

set_target_properties(arc-third-party-jolt PROPERTIES EXPORT_NAME _Jolt)
install(TARGETS arc-third-party-jolt
    EXPORT ARCTargets
    COMPONENT sdk-private)
