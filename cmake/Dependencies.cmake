# Existing checkouts are useful for offline builds. Default downloads are
# immutable archives with checksums from the commits used in the paper.
include(FetchContent)
set(SBB_BB_SOURCE "" CACHE PATH "Path to the pinned Beyond Blossom source tree")
set(SBB_STIM_SOURCE "" CACHE PATH "Path to the pinned Stim source tree")
set(BB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BB_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(BB_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
if(NOT SBB_BB_SOURCE)
    FetchContent_Declare(sbb_bb
        URL https://codeload.github.com/Edgarrrrrr/beyond-blossom/tar.gz/0b6768e315f54e61cfd8d6e8a205cc68542eef1f
        URL_HASH SHA256=1c79b614a1260fb6f0efd2fac82460c70653b14939ec162b8f6fb7366a941366
        SOURCE_SUBDIR skip_automatic_subdirectory)
    FetchContent_MakeAvailable(sbb_bb)
    set(SBB_BB_SOURCE "${sbb_bb_SOURCE_DIR}")
endif()
if(SBB_STIM_SOURCE)
    set(FETCHCONTENT_SOURCE_DIR_STIM "${SBB_STIM_SOURCE}")
endif()
# Beyond Blossom adds libstim itself. Register its source first so its own
# FetchContent call uses this pinned archive instead of cloning full history.
FetchContent_Declare(stim
    URL https://codeload.github.com/quantumlib/Stim/tar.gz/1320ad7eac7de34d2e9c70daa44fbc6d84174450
    URL_HASH SHA256=5c1cb841d465e3a60787ff91ea20e984276ed39ac9cdfebf64086a37311aebc0)
add_subdirectory("${SBB_BB_SOURCE}" "${CMAKE_BINARY_DIR}/bb" EXCLUDE_FROM_ALL)
FetchContent_GetProperties(stim SOURCE_DIR SBB_STIM_SOURCE)

# The reference uses the upstream spatial kernels with the time extent of
# the supplied trajectory. Only the grid allocator translation unit changes.
include("${CMAKE_CURRENT_LIST_DIR}/LongTrajectories.cmake")
