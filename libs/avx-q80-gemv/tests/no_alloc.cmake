# SPDX-License-Identifier: MIT
# Inspect every backend, including any that cannot run on the test host.
execute_process(COMMAND "${NM}" -u -C "${ARCHIVE}"
                OUTPUT_VARIABLE imports COMMAND_ERROR_IS_FATAL ANY)
if(imports MATCHES "[ \t]U (operator new|malloc|calloc|realloc|aligned_alloc|posix_memalign)")
    message(FATAL_ERROR "Library references an allocator: ${CMAKE_MATCH_1}")
endif()
