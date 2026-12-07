# Beyond Blossom's compile-time spatial strides do not depend on the number
# of time layers. Supply the actual temporal extent to its allocation routine
# while retaining the upstream flood, predecode, SIMD and matching kernels.
set(_grid_rel "src/beyond_blossom/structured/grid/static_grid.cc")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SBB_BB_SOURCE}/${_grid_rel}")
file(READ "${SBB_BB_SOURCE}/${_grid_rel}" _orig)
set(_grid "${_orig}")
string(REPLACE "GridSimd simd) {" "GridSimd simd, size_t nt) {" _grid "${_grid}")
string(REPLACE "c.nt = Box::nt;" "c.nt = nt;\n    const size_t volume = Box::nx * Box::ny * nt;" _grid "${_grid}")
string(REPLACE "Box::volume" "volume" _grid "${_grid}")
set(_registry [=[if (spec.rounds == Distance)
        configure_component<StaticGridBox<Distance + 2, Distance + 2, Distance + 3>, Stencil>(c, spec.simd);
    else if (spec.rounds == 3 * Distance)
        configure_component<StaticGridBox<Distance + 2, Distance + 2, 3 * Distance + 3>, Stencil>(c, spec.simd);
    else
        throw std::invalid_argument("Static grid registry supports rounds=d or rounds=3*d.");]=])
string(FIND "${_grid}" "${_registry}" _found)
if(_found LESS 0)
    message(FATAL_ERROR "Unexpected Beyond Blossom grid registry. Check the runtime-time-extent adaptation.")
endif()
string(REPLACE "${_registry}" [=[if (spec.rounds > (UINT32_MAX / ((Distance + 2) * (Distance + 2))) - 3)
        throw std::length_error("Grid cell ids exceed uint32");
    configure_component<StaticGridBox<Distance + 2, Distance + 2, 1>, Stencil>(c, spec.simd, spec.rounds + 3);]=] _grid "${_grid}")
set(_adapted "${CMAKE_CURRENT_BINARY_DIR}/long_static_grid.cc")
file(CONFIGURE OUTPUT "${_adapted}" CONTENT "${_grid}" @ONLY)
get_target_property(_sources libbeyond_blossom SOURCES)
list(FILTER _sources EXCLUDE REGEX "(^|/)structured/grid/static_grid[.]cc$")
list(APPEND _sources "${_adapted}")
set_property(TARGET libbeyond_blossom PROPERTY SOURCES "${_sources}")
