execute_process(
    COMMAND "${OBJDUMP}" -d -C -Mintel "${LIBRARY}"
    COMMAND "${CHECKER}"
    COMMAND_ERROR_IS_FATAL ANY)
