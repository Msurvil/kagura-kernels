add_executable(test_sha256 sha.cpp)
target_link_libraries(test_sha256 PRIVATE base_extractor)
add_test(NAME sha256_fips180_4 COMMAND test_sha256)

add_executable(test_sha256_portable sha.cpp ../src/sha256.cpp)
target_include_directories(test_sha256_portable PRIVATE ../include)
target_compile_features(test_sha256_portable PRIVATE cxx_std_20)
target_compile_definitions(test_sha256_portable PRIVATE BASE_EXTRACTOR_PORTABLE_SHA)
add_test(NAME sha256_portable COMMAND test_sha256_portable)

add_executable(test_base_extractor extract.cpp)
target_include_directories(test_base_extractor PRIVATE ../src)
target_link_libraries(test_base_extractor PRIVATE base_extractor)
foreach(name IN ITEMS eight_shard_parity pure_keep mixed_offsets pure_drop filters
    scalar_and_empty resume_truncated resume_checkpoint resume_source_change
    reject_corrupt_shard reject_manifest_tampering reject_bad_header
    reject_bad_offsets offsets_64_bit reject_overflow reject_bad_index bounded_buffer json_unicode)
  add_test(NAME ${name} COMMAND test_base_extractor ${name})
endforeach()
add_test(NAME cli_smoke COMMAND ${CMAKE_COMMAND}
  -DGENERATOR=$<TARGET_FILE:test_base_extractor>
  -DCLI=$<TARGET_FILE:safetensors-official-base-extractor>
  -DROOT=${CMAKE_CURRENT_BINARY_DIR}/cli-data
  -P ${CMAKE_CURRENT_SOURCE_DIR}/smoke.cmake)
