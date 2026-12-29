# SPDX-License-Identifier: MIT
# Inspect the actual library artifact, even when there is no CUDA driver.
execute_process(COMMAND "${DUMP}" --dump-resource-usage "${LIB}"
                OUTPUT_VARIABLE resources COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "STACK:0[ \t]+SHARED:[0-9]+[ \t]+LOCAL:0" clean "${resources}")
list(LENGTH clean count)
if(NOT count EQUAL 11 OR NOT resources MATCHES "arch = sm_86")
    message(FATAL_ERROR "Expected 11 sm_86 kernels with zero stack and local bytes\n${resources}")
endif()

execute_process(COMMAND "${DUMP}" --dump-sass "${LIB}"
                OUTPUT_VARIABLE sass COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "Function : [^\r\n]*|LDG[.A-Z]*128" entries "${sass}")
set(count 0)
foreach(entry IN LISTS entries)
    if(entry MATCHES "Function :")
        set(kernel "${entry}")
    elseif(kernel MATCHES "fused_kernel")
        math(EXPR count "${count} + 1")
        set(kernel "")
    endif()
endforeach()
if(NOT count EQUAL 8)
    message(FATAL_ERROR "Expected a 128-bit global load in each of 8 fused kernels, found ${count}")
endif()
