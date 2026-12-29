# Offline checks of the shipped sm_86 image, independent of the CUDA driver.
execute_process(COMMAND "${INSPECT}" --dump-resource-usage --dump-ptx "${IMAGE}"
                OUTPUT_VARIABLE dump COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "LOCAL:0([ \t]|\n)" zero_local "${dump}")
list(LENGTH zero_local kernels)
if(NOT kernels EQUAL 5 OR dump MATCHES "(STACK|LOCAL):[1-9]")
  message(FATAL_ERROR "Expected five kernels with zero stack and local memory")
endif()

# PTX distinguishes packed uint4 weights from float4 inputs.
string(REGEX MATCHALL "ld[.]global[^ \t\n]*[.]v4[.]u32" loads "${dump}")
list(LENGTH loads vectors)
if(vectors LESS 10)
  message(FATAL_ERROR "Expected two vectorized weight loads per kernel")
endif()

# Cover synchronous device allocators too, which may leave no graph nodes.
if(UNIX AND NM)
  execute_process(COMMAND "${NM}" -u "${IMAGE}"
                  OUTPUT_VARIABLE symbols COMMAND_ERROR_IS_FATAL ANY)
  if(symbols MATCHES "cuda(Malloc|Free|DeviceSynchronize|StreamSynchronize|EventSynchronize)")
    message(FATAL_ERROR "Unexpected CUDA allocation or synchronization in launch library")
  endif()
endif()
