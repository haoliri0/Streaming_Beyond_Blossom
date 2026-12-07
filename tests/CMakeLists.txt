foreach(engine IN ITEMS full-graph exact-sync exact-temporal-v3 exact-temporal-v4 window-sync window-temporal window-async-css ingress-exact ingress-window)
  add_test(NAME smoke-${engine} COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/smoke.py"
      ${engine} "$<TARGET_FILE_DIR:${engine}>")
  set_tests_properties(smoke-${engine} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endforeach()
