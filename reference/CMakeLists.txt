add_executable(full-graph main.cc)
target_include_directories(full-graph PRIVATE "${PROJECT_SOURCE_DIR}/common")
target_link_libraries(full-graph PRIVATE BeyondBlossom::decoder)
