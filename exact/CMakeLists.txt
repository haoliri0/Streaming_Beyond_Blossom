include(upstream-sources.cmake)
find_package(Threads REQUIRED)

# These two header layouts change the native ABI. Every matching translation
# unit used by one engine must see the same overlays as its application.
add_library(exact-native-options INTERFACE)
target_compile_features(exact-native-options INTERFACE cxx_std_20)
target_include_directories(exact-native-options INTERFACE
    "${SBB_BB_SOURCE}/src" "${SBB_STIM_SOURCE}/src")
target_compile_definitions(exact-native-options INTERFACE
    BB_COMPONENT_OWNER_AUDIT=0 BB_ENABLE_PROFILE=0
    BB_M4_SPATIAL_COMPONENT_THRESHOLD=64 BB_PREDECODE_CAP_3X128=0
    BB_PREDECODE_CAP_CACHE=0 BB_PREDECODE_ENABLED=1
    BB_PREDECODE_NEIGHBORHOOD_SIMD=0 BB_PREDECODE_SIMD=1 BB_PREDECODE_STRATEGY=0
    BB_SHARED_COMPONENT_PARALLELISM=2 BB_SHARED_IMPORT_PLAN=0
    BB_STRUCTURED_PROFILE_COUNTERS=0 BB_STRUCTURED_PROFILE_TIMELINE=0
    BB_STRUCTURED_PROFILE_TIMERS=0 BB_STRUCTURED_STORAGE_DIRECTIONS=12
    BB_TAILRESET_PREDECODE_MODE=0 BB_TAILRESET_SYNDROME_STATS=0)
target_link_libraries(exact-native-options INTERFACE libstim Threads::Threads OpenMP::OpenMP_CXX)

# Synchronous fusion uses epoch-backed blossom regions and a cut-aware flooder.
add_library(exact-sync-kernel STATIC
    ${exact_upstream_sources}
    "${SBB_BB_SOURCE}/src/beyond_blossom/structured/flooder/graph_flooder.cc"
    sync/registry/long_static_grid.cc sync/registry/long_one_hop.cc
    sync/lazy_flooder.cc sync/window.cc)
target_include_directories(exact-sync-kernel PUBLIC sync sync/region_include)
target_compile_definitions(exact-sync-kernel PUBLIC SBB_EPOCH_REGION_STORAGE=1
    SBB_EPOCH_REGION_ARENA=1 SBB_NATIVE_ROLLING_SEAMS=1 SBB_LAZY_FLOODER=1)
target_link_libraries(exact-sync-kernel PUBLIC exact-native-options)
add_executable(exact-sync sync/bench.cc)
target_link_libraries(exact-sync PRIVATE exact-sync-kernel)

# Both temporal engines use the same dictionary and witness implementation.
# The distance registries and application code are version-specific.
add_library(exact-temporal-options INTERFACE)
target_include_directories(exact-temporal-options INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/temporal/overlay")
target_compile_definitions(exact-temporal-options INTERFACE SBB_SHARED_DICTIONARY)
# The frozen temporal kernels use x86 AVX2 intrinsics.
target_compile_options(exact-temporal-options INTERFACE -mavx2)
target_link_libraries(exact-temporal-options INTERFACE exact-native-options)
add_library(exact-temporal-native STATIC
    ${exact_upstream_sources} temporal/witness_graph_flooder.cc)
target_link_libraries(exact-temporal-native PUBLIC exact-temporal-options)

foreach(version IN ITEMS v3 v4)
    set(target exact-temporal-${version})
    add_executable(${target}
        ${version}/pipeline_main.cc ${version}/fast_exact.cc ${version}/fast_exact_parallel.cc
        temporal/fast_exact_paged_flooder.cc
        ${version}/registry/long_static_grid.cc ${version}/registry/long_one_hop.cc)
    target_include_directories(${target} PRIVATE ${version} temporal)
    target_compile_definitions(${target} PRIVATE SBB_OPTIMIZED=1 SBB_SHARED_MASK_KERNEL
        FAST_EXACT_STRUCTURED_LEAVES FAST_EXACT_CHEAP_REPAIR FAST_EXACT_SHARED_GRID
        FAST_EXACT_IMPLICIT_REPAIR FAST_EXACT_DIRECT_SEEDS FAST_EXACT_SPARSE_WARM
        FAST_EXACT_PEEL_LEAVES FAST_EXACT_INLINE_PARTS FAST_EXACT_METRIC_LEAVES
        FAST_EXACT_PAGED_REPAIR SBB_WITNESS FAST_EXACT_MAX_GRID_DISTANCE=81)
    target_link_libraries(${target} PRIVATE exact-temporal-native)
endforeach()
target_compile_definitions(exact-temporal-v4 PRIVATE FAST_EXACT_COMPACT_PART
    FAST_EXACT_COMPACT_CONTACTS FAST_EXACT_EVEN_GRID FAST_EXACT_TERMINAL_RETIRE)
