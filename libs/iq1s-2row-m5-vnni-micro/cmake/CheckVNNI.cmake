# Check the actual encoding without executing any host-specific instructions.
# Some compilers expose the unsuffixed spelling only for AVX512VL (EVEX).
function(iq1s_check_vnni)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/check-vnni")
    file(MAKE_DIRECTORY "${dir}")
    foreach(spelling IN ITEMS _mm256_dpbusd_avx_epi32 _mm256_dpbusd_epi32)
        file(WRITE "${dir}/probe.cpp" "
            #include <immintrin.h>
            extern \"C\" __m256i probe(__m256i s, __m256i w, __m256i x) {
                return ${spelling}(s, w, x);
            }")
        try_compile(compiled "${dir}/work" "${dir}/probe.cpp"
                    COMPILE_DEFINITIONS ${ARGN}
                    COPY_FILE "${dir}/probe.lib")
        if(compiled)
            file(READ "${dir}/probe.lib" bytes HEX)
            # VEX.256.66.0F38.W0 50 /r
            if(bytes MATCHES "c4[02468ace]2[0-7][5d]50")
                message(STATUS "VEX AVX-VNNI intrinsic: ${spelling}")
                if(spelling STREQUAL "_mm256_dpbusd_epi32")
                    set_property(SOURCE src/vnni.cpp APPEND PROPERTY COMPILE_DEFINITIONS
                                 IQ1S_UNSUFFIXED_VNNI=1)
                endif()
                return()
            endif()
        endif()
    endforeach()
    message(FATAL_ERROR "Compiler must support 256-bit VEX AVX-VNNI (VPDPBUSD)")
endfunction()
