add_executable(full-graph main.cc)
target_link_libraries(full-graph PRIVATE sbb-common BeyondBlossom::decoder)
