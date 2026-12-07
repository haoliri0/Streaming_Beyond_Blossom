# The producer and collector only exchange geometry, detector IDs and result frames.
foreach(role IN ITEMS producer collector)
  add_executable(ingress-${role} ${role}.cc)
  target_include_directories(ingress-${role} PRIVATE "${PROJECT_SOURCE_DIR}/common")
endforeach()
foreach(method IN ITEMS exact window)
  add_executable(ingress-${method} ${method}.cc)
  target_link_libraries(ingress-${method} PRIVATE ${method}-sync-kernel)
endforeach()
