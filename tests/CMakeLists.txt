function(sbb_test name engine)
    add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/smoke.py"
        ${engine} "$<TARGET_FILE_DIR:${engine}>" ${ARGN})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endfunction()

foreach(engine IN ITEMS full-graph exact-sync exact-temporal-v3 exact-temporal-v4
                        window-sync window-temporal window-async-css ingress-exact ingress-window)
    sbb_test(smoke-${engine} ${engine})
endforeach()
foreach(engine IN ITEMS exact-sync window-sync)
    sbb_test(paced-${engine} ${engine} --paced)
endforeach()
