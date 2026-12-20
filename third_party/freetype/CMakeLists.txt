option(ARC_USE_SYSTEM_FREETYPE "Use a system-provided FreeType package" OFF)
set(_arc_freetype_notice "${CMAKE_CURRENT_SOURCE_DIR}/FreeType.txt")

if(ARC_USE_SYSTEM_FREETYPE)
    find_package(Freetype REQUIRED)
    add_library(arc-third-party-freetype INTERFACE)
    target_link_libraries(arc-third-party-freetype INTERFACE Freetype::Freetype)
elseif(ARC_FETCH_THIRD_PARTY)
    enable_language(C)
    set(FT_DISABLE_ZLIB ON CACHE BOOL "" FORCE)
    set(FT_DISABLE_BZIP2 ON CACHE BOOL "" FORCE)
    set(FT_DISABLE_PNG ON CACHE BOOL "" FORCE)
    set(FT_DISABLE_HARFBUZZ ON CACHE BOOL "" FORCE)
    set(FT_DISABLE_BROTLI ON CACHE BOOL "" FORCE)
    set(FT_ENABLE_ERROR_STRINGS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(freetype
        GIT_REPOSITORY https://github.com/freetype/freetype.git
        GIT_TAG c740f0fda4274d6ffd2e5b64a25b06ef69803a07)
    # ARC distributes a static font rasterizer with the SDK.
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_MakeAvailable(freetype)
    # Carry the upstream credit and bundled-driver notices into runnable packages.
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/FreeType.txt" _arc_notice_text)
    foreach(_notice docs/FTL.TXT LICENSE.TXT src/bdf/README src/pcf/README)
        file(READ "${freetype_SOURCE_DIR}/${_notice}" _arc_notice_part)
        string(APPEND _arc_notice_text "\n--- ${_notice} ---\n${_arc_notice_part}\n")
    endforeach()
    foreach(_notice src/base/fthash.c src/gzip/zlib.h src/autofit/ft-hb-ft.c)
        file(READ "${freetype_SOURCE_DIR}/${_notice}" _arc_notice_part)
        string(FIND "${_arc_notice_part}" "#include" _arc_notice_end)
        string(SUBSTRING "${_arc_notice_part}" 0 ${_arc_notice_end} _arc_notice_part)
        string(APPEND _arc_notice_text "\n--- ${_notice} copyright notice ---\n${_arc_notice_part}\n")
    endforeach()
    set(_arc_freetype_notice "${CMAKE_CURRENT_BINARY_DIR}/FreeType.txt")
    file(WRITE "${_arc_freetype_notice}" "${_arc_notice_text}")
    set_target_properties(freetype PROPERTIES POSITION_INDEPENDENT_CODE ON EXPORT_NAME _FreeTypeStatic)
    if(MSVC)
        target_compile_options(freetype PRIVATE /W0)
    else()
        target_compile_options(freetype PRIVATE -w)
    endif()
    add_library(arc-third-party-freetype INTERFACE)
    target_link_libraries(arc-third-party-freetype INTERFACE freetype)
    install(TARGETS freetype EXPORT ARCTargets
        ARCHIVE DESTINATION "lib/${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}/$<CONFIG>"
        COMPONENT sdk-private)
    install(FILES "${freetype_SOURCE_DIR}/docs/FTL.TXT"
        DESTINATION share/arc/licenses/freetype COMPONENT sdk-private)
    install(DIRECTORY "${freetype_SOURCE_DIR}/include/" DESTINATION include/freetype2
        COMPONENT sdk-private PATTERN ftconfig.h EXCLUDE PATTERN ftoption.h EXCLUDE)
    install(FILES "${freetype_BINARY_DIR}/include/freetype/config/ftconfig.h"
                  "${freetype_BINARY_DIR}/include/freetype/config/ftoption.h"
        DESTINATION include/freetype2/freetype/config COMPONENT sdk-private)
else()
    message(FATAL_ERROR "FreeType requires ARC_FETCH_THIRD_PARTY or ARC_USE_SYSTEM_FREETYPE")
endif()
set_target_properties(arc-third-party-freetype PROPERTIES EXPORT_NAME _FreeType)
install(TARGETS arc-third-party-freetype EXPORT ARCTargets COMPONENT sdk-private)
install(FILES "${_arc_freetype_notice}" DESTINATION share/arc/licenses COMPONENT sdk-private)
