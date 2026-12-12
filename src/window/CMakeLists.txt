add_library(window-native STATIC ${sbb_matching_sources} ${sbb_grid_sources})
target_include_directories(window-native PUBLIC
    overlay ../native "${SBB_BB_SOURCE}/src" "${SBB_STIM_SOURCE}/src")
target_compile_definitions(window-native
    PUBLIC SBB_SHARED_DICTIONARY BB_ENABLE_PROFILE=0
    PRIVATE SBB_EXTENDED_GRID SBB_EVEN_GRID)
target_link_libraries(window-native PUBLIC
    sbb-common libstim beyond_blossom_build_options OpenMP::OpenMP_CXX)

# All three modes compile the same solver. Specialize table ownership
# and predecoding at build time so the hot loop has no mode switch.
add_library(window-sync-kernel STATIC fast_window.cc)
target_include_directories(window-sync-kernel PUBLIC common)
target_link_libraries(window-sync-kernel PUBLIC window-native)
add_executable(window-sync replay.cc)
target_compile_definitions(window-sync PRIVATE SBB_WINDOW_OBSERVABLE_TIMING)
target_link_libraries(window-sync PRIVATE window-sync-kernel)

add_executable(window-async-css replay.cc fast_window.cc)
target_include_directories(window-async-css PRIVATE async-css common)
target_compile_definitions(window-async-css PRIVATE SBB_WINDOW_ASYNC_CSS)
target_link_libraries(window-async-css PRIVATE window-native)

add_executable(window-temporal temporal/driver.cc ../reference/window.cc fast_window.cc)
target_include_directories(window-temporal PRIVATE temporal common ../reference)
target_compile_definitions(window-temporal PRIVATE
    SBB_REQUIRE_DISTANCE_THREE SBB_WINDOW_PIPE_SHARE_GEOMETRY=1
    SBB_WINDOW_PIPE_RING=1 SBB_WINDOW_PIPE_LOCAL_CARRY=1)
target_link_libraries(window-temporal PRIVATE window-native)
