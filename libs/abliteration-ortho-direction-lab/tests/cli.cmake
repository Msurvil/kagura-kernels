set(dir "${CMAKE_CURRENT_BINARY_DIR}/cli-test")
file(MAKE_DIRECTORY "${dir}")
file(REMOVE "${dir}/delta.A.txt" "${dir}/delta.B.txt" "${dir}/projected")
file(WRITE "${dir}/weights" "2 3\n1 2 3\n4 5 6\n")
file(WRITE "${dir}/pos1" "1 3\n1 0 0\n")
file(WRITE "${dir}/pos2" "1 3\n0 1 0\n")
file(WRITE "${dir}/neg" "1 3\n0 0 0\n")

execute_process(COMMAND "${LAB}" --backend scalar --projected projected weights delta pos1 neg pos2 neg
    WORKING_DIRECTORY "${dir}" RESULT_VARIABLE status OUTPUT_VARIABLE report)
if(NOT status EQUAL 0 OR NOT report MATCHES "rank=2 " OR NOT report MATCHES "residual_alignment=0")
    message(FATAL_ERROR "Unexpected CLI result: ${report}")
endif()

function(check_file name expected)
    file(READ "${dir}/${name}" actual)
    string(STRIP "${actual}" actual)
    if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "Unexpected ${name}: ${actual}")
    endif()
endfunction()

check_file(weights "2 3\n1 2 3\n4 5 6")
check_file(delta.A.txt "2 2\n-1 -2\n-4 -5")
check_file(delta.B.txt "2 3\n1 0 0\n0 1 0")
check_file(projected "2 3\n0 0 3\n0 0 6")

execute_process(COMMAND "${LAB}" --projected weights weights second pos1 neg
    WORKING_DIRECTORY "${dir}" RESULT_VARIABLE status ERROR_QUIET)
if(status EQUAL 0)
    message(FATAL_ERROR "Overwrote an input")
endif()
check_file(weights "2 3\n1 2 3\n4 5 6")
