# All translation units in a window executable must agree on how grid tables are
# stored. Build the pinned Beyond Blossom sources with that layout, replacing
# its two fixed-round translation units with the streaming versions.
set(window_native_sources
    structured/decoder.cc
    unstructured/predecode/one_hop_predecoder.cc
    driver/namespaced_main.cc
    driver/mwpm_decoding.cc
    unstructured/flooder/graph.cc
    unstructured/flooder/detector_node.cc
    unstructured/interop/compressed_edge.cc
    unstructured/flooder/graph_fill_region.cc
    unstructured/flooder/match.cc
    unstructured/flooder/graph_flooder.cc
    unstructured/matcher/alternating_tree.cc
    unstructured/matcher/mwpm.cc
    unstructured/interop/region_edge.cc
    unstructured/interop/mwpm_event.cc
    unstructured/tracker/flood_check_event.cc
    unstructured/diagram/animation_main.cc
    unstructured/diagram/mwpm_diagram.cc
    unstructured/search/search_graph.cc
    unstructured/search/search_detector_node.cc
    unstructured/search/search_flooder.cc
    driver/user_graph.cc
    rand/rand_gen.cc
    driver/backend_user_graph.cc
    driver/decoder_strategy.cc
    structured/diagram/mwpm_diagram.cc
    structured/driver/component_decoder.cc
    structured/driver/shared_component_decoder.cc
    structured/driver/mwpm_decoding.cc
    structured/flooder/detector_node.cc
    structured/flooder/graph.cc
    structured/flooder/graph_fill_region.cc
    structured/flooder/graph_flooder.cc
    structured/flooder/match.cc
    structured/flooder_matcher_interop/compressed_edge.cc
    structured/flooder_matcher_interop/mwpm_event.cc
    structured/flooder_matcher_interop/region_edge.cc
    structured/matcher/alternating_tree.cc
    structured/matcher/mwpm.cc
    structured/search/search_detector_node.cc
    structured/search/search_flooder.cc
    structured/search/search_graph.cc
    structured/tracker/flood_check_event.cc
)
list(TRANSFORM window_native_sources PREPEND "${SBB_BB_SOURCE}/src/beyond_blossom/")
add_library(window-native STATIC ${window_native_sources}
    native/long_static_grid.cc native/long_one_hop.cc)
target_include_directories(window-native PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/native/include" "${SBB_BB_SOURCE}/src" "${SBB_STIM_SOURCE}/src")
target_compile_features(window-native PUBLIC cxx_std_20)
target_compile_definitions(window-native PUBLIC SBB_SHARED_DICTIONARY BB_ENABLE_PROFILE=0)
target_link_libraries(window-native PUBLIC libstim beyond_blossom_build_options OpenMP::OpenMP_CXX)

add_library(window-sync-kernel STATIC sync/fast_window.cc)
target_include_directories(window-sync-kernel PUBLIC sync common "${CMAKE_CURRENT_SOURCE_DIR}/../common")
target_link_libraries(window-sync-kernel PUBLIC window-native)
add_executable(window-sync sync/replay.cc)
target_link_libraries(window-sync PRIVATE window-sync-kernel)

add_executable(window-async-css async-css/replay.cc async-css/fast_window.cc)
target_include_directories(window-async-css PRIVATE async-css common "${CMAKE_CURRENT_SOURCE_DIR}/../common")
target_link_libraries(window-async-css PRIVATE window-native)

add_executable(window-temporal temporal/driver.cc temporal/window.cc temporal/cursor.cc)
target_include_directories(window-temporal PRIVATE temporal common)
target_compile_definitions(window-temporal PRIVATE
    SBB_WINDOW_PIPE_SHARE_GEOMETRY=1 SBB_WINDOW_PIPE_RING=1 SBB_WINDOW_PIPE_LOCAL_CARRY=1)
target_link_libraries(window-temporal PRIVATE window-native)
