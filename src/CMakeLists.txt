add_library(sbb-common INTERFACE)
target_include_directories(sbb-common INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/common")

# The overlays change the native data layout. Each kernel must compile the
# upstream sources against its own headers, including the replacement grid.
get_target_property(sbb_matching_sources libbeyond_blossom SOURCES)
list(FILTER sbb_matching_sources EXCLUDE REGEX "/(long_static_grid|structured/predecode/one_hop_predecoder)[.]cc$")
list(TRANSFORM sbb_matching_sources PREPEND "${SBB_BB_SOURCE}/" REGEX "^src/")
set(sbb_grid_sources
    "${CMAKE_CURRENT_SOURCE_DIR}/native/long_static_grid.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/native/long_one_hop.cc")

add_subdirectory(reference)
add_subdirectory(exact)
add_subdirectory(window)
