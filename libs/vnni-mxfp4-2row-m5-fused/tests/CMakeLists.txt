add_executable(mxfp4_tests tests.cpp)
target_link_libraries(mxfp4_tests PRIVATE mxfp4)
mxfp4_target(mxfp4_tests)

foreach(test IN ITEMS format quantization nibble_order projection tails extremal
                      validation dispatch fused backend_parity all_tokens full_shape)
    add_test(NAME ${test} COMMAND mxfp4_tests ${test})
endforeach()

add_executable(mxfp4_allocations allocations.cpp)
target_link_libraries(mxfp4_allocations PRIVATE mxfp4)
mxfp4_target(mxfp4_allocations)
add_test(NAME zero_allocations COMMAND mxfp4_allocations)
