#pragma once

#include "mxfp4/block.hpp"

#include <cstddef>

namespace mxfp4 {

// Pointers must refer to device allocations. stream is a cudaStream_t passed
// as an opaque pointer so this header remains usable by a C++-only build.
void launch_gemv(const float* activations,
                 const BlockMXFP4* weights,
                 float* output,
                 std::size_t M,
                 std::size_t H,
                 std::size_t I,
                 void* stream = nullptr) noexcept;

void launch_prefill(const float* activations,
                    const BlockMXFP4* weights,
                    float* output,
                    std::size_t M,
                    std::size_t H,
                    std::size_t I,
                    void* stream = nullptr) noexcept;

void launch_dequantize_fp16(const BlockMXFP4* blocks,
                            std::uint16_t* values,
                            std::size_t block_count,
                            void* stream = nullptr) noexcept;

void launch_dequantize_bf16(const BlockMXFP4* blocks,
                            std::uint16_t* values,
                            std::size_t block_count,
                            void* stream = nullptr) noexcept;

} // namespace mxfp4

