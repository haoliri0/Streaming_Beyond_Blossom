foreach(role IN ITEMS producer collector)
    add_executable(ingress-${role} ${role}.cc)
    target_link_libraries(ingress-${role} PRIVATE sbb-common)
endforeach()

foreach(method IN ITEMS exact window)
    add_executable(ingress-${method} ${method}.cc)
    target_link_libraries(ingress-${method} PRIVATE ${method}-sync-kernel)
endforeach()
