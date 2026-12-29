# Works without a driver. The runtime attribute check covers the loaded kernel.
execute_process(COMMAND "${TOOL}" --dump-resource-usage "${BINARY}"
    OUTPUT_VARIABLE usage COMMAND_ERROR_IS_FATAL ANY)
message(STATUS "${usage}")
if(NOT usage MATCHES "arch = sm_86" OR
   NOT usage MATCHES "Function [^\n]*mixed_gemv[^\n]*\n[^\n]*STACK:0 [^\n]*LOCAL:0 ")
    message(FATAL_ERROR "Expected an sm_86 mixed_gemv with no stack or local memory")
endif()
