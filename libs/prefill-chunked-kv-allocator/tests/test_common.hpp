#pragma once
#include "prefill_chunked_kv_allocator/allocator.hpp"
#include <cassert>
#include <cstdint>
#include <vector>

using prefill_chunked_kv_allocator::ChunkedKVAllocator;

namespace test_support {
inline std::vector<std::uint64_t> make_tokens(std::size_t count, std::uint64_t seed = 1) {
    std::vector<std::uint64_t> result(count);
    for (std::size_t i = 0; i < count; ++i) result[i] = seed + i * 17U;
    return result;
}

inline void require_ok(ChunkedKVAllocator::Error error) { assert(error == ChunkedKVAllocator::Error::ok); }
inline void require_ok(const ChunkedKVAllocator::ReserveResult& result) { assert(static_cast<bool>(result)); }
inline void require_ok(const ChunkedKVAllocator::CommitResult& result) { assert(static_cast<bool>(result)); }
} // namespace test_support
