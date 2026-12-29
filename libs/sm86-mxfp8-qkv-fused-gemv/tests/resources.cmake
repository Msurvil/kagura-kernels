# Offline check of the sm_86 cubin, independent of driver or GPU availability.
execute_process(COMMAND "${DUMP}" --dump-resource-usage "${ARCHIVE}"
                OUTPUT_VARIABLE report COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "LOCAL:[0-9]+" local "${report}")
list(LENGTH local entries)
if(NOT report MATCHES "arch = sm_86" OR NOT entries EQUAL 8 OR
   report MATCHES "(LOCAL|STACK):[1-9]")
    message(FATAL_ERROR "Expected eight sm_86 kernels with zero stack and local memory.\n${report}")
endif()
message(STATUS "Confirmed zero stack and local memory on all eight sm_86 kernels")
