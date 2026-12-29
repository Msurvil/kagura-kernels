add_executable(iq_tests tests.cpp allocations.cpp)
target_link_libraries(iq_tests PRIVATE iq::micro)
iq_warnings(iq_tests)

foreach(test IN ITEMS layouts codebooks iq2_xs iq2_s iq3_xxs quantize expert allocations validation)
    add_test(NAME ${test} COMMAND iq_tests ${test})
endforeach()
add_test(NAME native_vnni COMMAND iq_tests native_vnni)
set_tests_properties(native_vnni PROPERTIES SKIP_RETURN_CODE 77)

if(CMAKE_OBJDUMP AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT IQ_SANITIZE)
    add_test(NAME simd_instructions COMMAND ${CMAKE_COMMAND}
        -DOBJDUMP=${CMAKE_OBJDUMP} -DLIBRARY=$<TARGET_FILE:iq_vnni_micro>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/isa.cmake)
endif()
