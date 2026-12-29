function(slab_test target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE ddr5::expert_slab Threads::Threads)
    ddr5_configure(${target})
endfunction()

slab_test(slab_tests pool.cpp)
foreach(case IN ITEMS invalid_geometry overflow hard_ceiling layout_model allocation_order
                      invalid_returns random_model concurrent_access)
    add_test(NAME slab.${case} COMMAND slab_tests ${case})
endforeach()

slab_test(mapping_tests mapping.cpp)
foreach(case IN ITEMS policy prefault release)
    add_test(NAME mapping.${case} COMMAND mapping_tests ${case})
endforeach()

slab_test(hot_path hot_path.cpp)
add_test(NAME slab.zero_alloc_hot_path COMMAND hot_path)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    slab_test(linux_failures linux_failures.cpp)
    target_link_options(linux_failures PRIVATE
        -Wl,--wrap=mmap -Wl,--wrap=madvise -Wl,--wrap=munmap)
    add_test(NAME mapping.fault_injection COMMAND linux_failures)
endif()
