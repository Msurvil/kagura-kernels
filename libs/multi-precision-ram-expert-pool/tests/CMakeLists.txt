add_executable(mpram_tests tests.cpp allocations.cpp)
target_include_directories(mpram_tests PRIVATE ../src ../support)
target_link_libraries(mpram_tests PRIVATE mpram)
foreach(case IN ITEMS layouts codebooks known_vectors quantization mxfp4 iq2_xxs iq1_s
        mixed_layer avx_vnni scattered_views row_tiles topology rounds concurrent
        zero_allocations invalid_shapes exact_swiglu)
    add_test(NAME ${case} COMMAND mpram_tests ${case})
    set_tests_properties(${case} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
endforeach()
