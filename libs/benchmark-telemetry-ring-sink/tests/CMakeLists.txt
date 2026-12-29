add_executable(telemetry_tests tests.cpp)
target_link_libraries(telemetry_tests PRIVATE telemetry)
foreach(test IN ITEMS spsc_stress overflow histogram_accuracy histogram_bounds
                      merge_commutativity json_round_trip json_validation
                      regression_threshold async_snapshots sink_shutdown sink_errors)
    add_test(NAME ${test} COMMAND telemetry_tests ${test})
    set_tests_properties(${test} PROPERTIES TIMEOUT 45)
endforeach()

add_executable(telemetry_allocations allocations.cpp)
target_link_libraries(telemetry_allocations PRIVATE telemetry)
add_test(NAME producer_zero_allocations COMMAND telemetry_allocations)
add_test(NAME diff_cli COMMAND ${CMAKE_COMMAND}
         -DEXAMPLE=$<TARGET_FILE:telemetry_example> -DDIFF=$<TARGET_FILE:telemetry_diff>
         -P ${CMAKE_CURRENT_SOURCE_DIR}/cli.cmake)
set_tests_properties(producer_zero_allocations diff_cli PROPERTIES TIMEOUT 45)
