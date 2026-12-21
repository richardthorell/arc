add_library(arc-editor-host STATIC
    src/arc_host.cpp
    src/data_asset_document.cpp
    src/editor_console.cpp
    src/editor_gizmo.cpp
    src/editor_defaults.cpp
    src/editor_interaction.cpp
    src/editor_history.cpp
    src/editor_state.cpp
    src/editor_viewport.cpp
    src/flow_play_runtime.cpp
    src/host_protocol.cpp
    src/material_asset.cpp
    src/material_instance_bridge.cpp
    src/material_inspection.cpp
    src/material_library.cpp
    src/material_preview.cpp
    src/material_preview_jobs.cpp
    src/material_preview_realizer.cpp
    src/model_preview.cpp
    src/prefab_document.cpp
    src/prefab_instance_inspection.cpp
    src/procedural_mesh.cpp
    src/project_module_loader.cpp
    src/scene_document.cpp
    src/terrain_rebuild.cpp
    src/terrain_heightmap_io.cpp
    src/texture_preview.cpp
    src/texture_preview_realizer.cpp
    src/viewport_render_stats.cpp
    src/world_environment_host.cpp
)
arc_configure_first_party_target(arc-editor-host)

# scene_document.cpp currently retains a legacy schema helper that is unused by
# the active serializer. Keep the warning visible without letting it defeat the
# warnings-as-errors build until that compatibility code is removed.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(src/scene_document.cpp PROPERTIES COMPILE_OPTIONS "-Wno-error=unused-function")
endif()

target_compile_features(arc-editor-host
    PUBLIC
        cxx_std_20
)

target_include_directories(arc-editor-host
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/inc"
)

if(MSVC)
    # The host protocol dispatch intentionally centralizes many command
    # specializations in arc_host.cpp; debug builds can exceed COFF's default
    # section count as editor capabilities grow.
    target_compile_options(arc-editor-host PRIVATE /bigobj)
endif()

target_link_libraries(arc-editor-host
    PUBLIC
        arc
        arc-render-tools
    PRIVATE
        arc-third-party-json
        arc-third-party-png
        arc-third-party-stb
        ${CMAKE_DL_LIBS}
)

if(NOT TARGET arc::editor-host)
    add_library(arc::editor-host ALIAS arc-editor-host)
endif()

set(ARC_HOST_PROCESS_SOURCES
    src/arc_host_process_main.cpp
    src/native_system_capabilities.h
    src/native_viewport_controller.h
)
if(WIN32)
    list(APPEND ARC_HOST_PROCESS_SOURCES
        src/windows/native_system_capabilities.cpp
    )
elseif(UNIX AND NOT APPLE AND NOT ANDROID)
    list(APPEND ARC_HOST_PROCESS_SOURCES
        src/linux/native_system_capabilities.cpp
    )
else()
    list(APPEND ARC_HOST_PROCESS_SOURCES
        src/native_system_capabilities_stub.cpp
    )
endif()

if(WIN32 AND ARC_BUILD_RENDER_VULKAN AND TARGET arc-render-vulkan)
    list(APPEND ARC_HOST_PROCESS_SOURCES
        src/windows/native_viewport_controller.cpp
    )
else()
    list(APPEND ARC_HOST_PROCESS_SOURCES
        src/native_viewport_controller_stub.cpp
    )
endif()

add_executable(arc_host_process ${ARC_HOST_PROCESS_SOURCES})
arc_configure_first_party_target(arc_host_process)

target_compile_features(arc_host_process
    PRIVATE
        cxx_std_20
)

target_link_libraries(arc_host_process
    PRIVATE
        arc-editor-host
)

if(ARC_BUILD_RENDER_VULKAN AND TARGET arc-render-vulkan)
    target_link_libraries(arc_host_process
        PRIVATE
            arc-render-vulkan
            arc-third-party-volk
    )
    target_compile_definitions(arc_host_process
        PRIVATE
            ARC_EDITOR_HOST_ENABLE_VULKAN_RENDER=1
            VK_NO_PROTOTYPES=1
    )
    add_custom_command(TARGET arc_host_process POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:arc-render-vulkan>"
            "$<TARGET_FILE_DIR:arc_host_process>"
        COMMENT "Copying the Vulkan backend beside the native editor host"
        VERBATIM)
endif()

install(TARGETS arc_host_process
    RUNTIME DESTINATION native
    COMPONENT editor-host)
if(ARC_BUILD_RENDER_VULKAN AND TARGET arc-render-vulkan)
    install(FILES "$<TARGET_FILE:arc-render-vulkan>"
        DESTINATION native
        COMPONENT editor-host)
endif()
if(MSVC)
    install(FILES "$<TARGET_PDB_FILE:arc_host_process>"
        DESTINATION symbols
        COMPONENT debug-symbols
        CONFIGURATIONS RelWithDebInfo Shipping
        OPTIONAL)
endif()

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
