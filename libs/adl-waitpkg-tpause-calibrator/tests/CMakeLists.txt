add_executable(waitpkg-tests tests.cpp)
target_link_libraries(waitpkg-tests PRIVATE adl::waitpkg)
target_include_directories(waitpkg-tests PRIVATE ../src ../bench)
adl_configure(waitpkg-tests)

foreach(name IN ITEMS cpuid rate conversion targets dispatch deadlines compensation
                      live_rate live_wait tuning percentiles)
    add_test(NAME ${name} COMMAND waitpkg-tests ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 20)
endforeach()

add_executable(waitpkg-allocations allocations.cpp)
target_link_libraries(waitpkg-allocations PRIVATE adl::waitpkg)
adl_configure(waitpkg-allocations)
add_test(NAME zero_allocations COMMAND waitpkg-allocations)
set_tests_properties(zero_allocations PROPERTIES TIMEOUT 20)

if(ADL_BUILD_BENCH)
    add_test(NAME benchmark_smoke COMMAND waitpkg-bench --samples 16 --tune)
    set_tests_properties(benchmark_smoke PROPERTIES PASS_REGULAR_EXPRESSION "50000 +yield" TIMEOUT 20)
    add_test(NAME reject_empty_benchmark COMMAND waitpkg-bench --samples 0)
    set_tests_properties(reject_empty_benchmark PROPERTIES WILL_FAIL TRUE)
endif()
