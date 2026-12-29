# SPDX-License-Identifier: MIT
# This check also runs on machines with a CUDA toolkit and no driver.
execute_process(COMMAND "${TOOL}" --dump-resource-usage "${LIBRARY}"
                OUTPUT_VARIABLE resources COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "LOCAL:[0-9]+" entries "${resources}")
list(LENGTH entries count)
if(NOT count EQUAL 8 OR NOT resources MATCHES "arch = sm_86")
    message(FATAL_ERROR "Expected eight sm_86 kernels. Found\n${resources}")
endif()
foreach(entry IN LISTS entries)
    if(NOT entry STREQUAL "LOCAL:0")
        message(FATAL_ERROR "Local memory found\n${resources}")
    endif()
endforeach()
message(STATUS "Verified zero local memory in all ${count} kernels")
