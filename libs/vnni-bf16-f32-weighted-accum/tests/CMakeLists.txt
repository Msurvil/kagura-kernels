function(vnni_test_program name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE vnni::weighted_accum)
    vnni_configure(${name})
    foreach(case IN LISTS ARGN)
        add_test(NAME ${case} COMMAND ${name} ${case})
    endforeach()
endfunction()

vnni_test_program(formats bf16_exhaustive fp16_exhaustive bf16_midpoints fp16_midpoints
                  random_binary32 conversion_tails rounding_modes)
vnni_test_program(accumulator bf16_all_shapes fp16_all_shapes f32_all_shapes
                  summation_order exceptional_values fp32_range_limits)
vnni_test_program(api dispatch invalid_arguments)
vnni_test_program(allocations zero_alloc_hot_path)
