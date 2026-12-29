# SPDX-License-Identifier: MIT
# Inspect the assembled cubin even on toolkit-only build machines.
execute_process(COMMAND "${TOOL}" --dump-resource-usage "${BINARY}"
                RESULT_VARIABLE status OUTPUT_VARIABLE report)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Unable to inspect sm_86 resource usage")
endif()
string(REGEX MATCHALL "STACK:[ \t]*[0-9]+[^\n]*LOCAL:[ \t]*[0-9]+" usage "${report}")
list(LENGTH usage count)
if(count LESS 5)
    message(FATAL_ERROR "Missing resource information for one or more kernels")
endif()
foreach(row IN LISTS usage)
    if(row MATCHES "(STACK|LOCAL):[ \t]*[1-9]")
        message(FATAL_ERROR "Nonzero CUDA stack or local memory usage")
    endif()
endforeach()
message(STATUS "${count} kernel entries verified with zero stack and local memory")
