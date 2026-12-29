# SPDX-License-Identifier: MIT
# Inspect the actual sm_86 object even on a compiler-only machine.
execute_process(COMMAND "${CUOBJDUMP}" --dump-resource-usage "${LIBRARY}"
    OUTPUT_VARIABLE usage ERROR_VARIABLE error RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "cuobjdump failed: ${error}")
endif()
string(REGEX MATCHALL "LOCAL:[ \t]*[0-9]+" entries "${usage}")
list(LENGTH entries count)
if(NOT count EQUAL 17 OR NOT usage MATCHES "arch = sm_86" OR
   usage MATCHES "(LOCAL|STACK):[ \t]*[1-9]")
    message(FATAL_ERROR "Expected 17 sm_86 kernels with zero local memory and stack.\n${usage}")
endif()
message(STATUS "Checked ${count} sm_86 kernels for local memory and stack usage")
