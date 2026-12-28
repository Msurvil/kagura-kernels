# SPDX-License-Identifier: MIT
# Small non-sector-periodic fixture. Five reads force a partial last batch.
string(REPEAT "0123456789abcdefg" 4096 payload)
set(input "${CMAKE_CURRENT_BINARY_DIR}/matrix-input.bin")
set(prefix "${CMAKE_CURRENT_BINARY_DIR}/matrix-check")
file(WRITE "${input}" "${payload}")
execute_process(COMMAND "${BENCH}" "${input}" --buffered --matrix --bytes 4097,16385
    --requests 5 --warmup 1 --compute-ms 0.05 --output "${prefix}" --format json
    OUTPUT_VARIABLE json RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Matrix benchmark failed")
endif()
file(READ "${prefix}.json" saved)
file(STRINGS "${prefix}.csv" csv)
file(STRINGS "${prefix}.md" markdown REGEX " OK [|]")
list(LENGTH csv csv_count)
list(LENGTH markdown md_count)
string(JSON count LENGTH "${json}")
if(NOT saved STREQUAL json OR NOT count EQUAL 72 OR NOT csv_count EQUAL 73 OR NOT md_count EQUAL 72)
    message(FATAL_ERROR "Missing or inconsistent matrix reports")
endif()
set(combinations "")
foreach(i RANGE 0 71)
    string(JSON row GET "${json}" ${i})
    foreach(field IN ITEMS slab_bytes batch_size qd sub_split batches GB_s verified_bytes
            warmup_verified_bytes pipeline_verified_bytes verification batch_p50_ms batch_p95_ms
            batch_p99_ms slab_p50_ms slab_p95_ms slab_p99_ms compute_mean_ms hidden_pct)
        string(JSON ${field} GET "${row}" ${field})
    endforeach()
    math(EXPR expected "5 * ${slab_bytes}")
    math(EXPR expected_batches "(5 + ${batch_size} - 1) / ${batch_size}")
    if(NOT verified_bytes EQUAL expected OR NOT pipeline_verified_bytes EQUAL expected
            OR NOT warmup_verified_bytes EQUAL slab_bytes OR NOT verification STREQUAL "OK"
            OR NOT batches EQUAL expected_batches OR NOT GB_s GREATER 0
            OR batch_p50_ms GREATER batch_p95_ms OR batch_p95_ms GREATER batch_p99_ms
            OR slab_p50_ms GREATER slab_p95_ms OR slab_p95_ms GREATER slab_p99_ms
            OR compute_mean_ms LESS 0.05 OR hidden_pct LESS 0 OR hidden_pct GREATER 100)
        message(FATAL_ERROR "Invalid metrics in row ${i}")
    endif()
    list(APPEND combinations "${slab_bytes}-${batch_size}-${qd}-${sub_split}")
endforeach()
list(REMOVE_DUPLICATES combinations)
list(LENGTH combinations distinct)
if(NOT distinct EQUAL 72)
    message(FATAL_ERROR "Duplicate configurations")
endif()
file(REMOVE "${input}" "${prefix}.csv" "${prefix}.md" "${prefix}.json")
