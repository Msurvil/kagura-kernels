// SPDX-License-Identifier: MIT
#include "flash_decode.hpp"

#include <array>
#include <cstdlib>
#include <new>

namespace {
std::size_t allocations{};
}

void* operator new(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace fdc;
    constexpr std::size_t heads = 7, dim = 256;
    std::array<float, heads * dim> q{}, out{}, partial{};
    std::array<float, 2 * dim> kv{};
    std::array<std::uint16_t, 2 * dim> packed{};
    std::array<std::uint32_t, 3> table{1, 0, 1};
    std::array<double, heads> maximum{}, sum{};
    Split split{partial, maximum, sum};
    const auto before = allocations;
    for (const auto backend : {Backend::Scalar, Backend::Auto}) {
        for (const auto type : {KVType::FP32, KVType::FP16, KVType::BF16}) {
            const void* data = type == KVType::FP32 ? static_cast<void*>(kv.data())
                                                    : static_cast<void*>(packed.data());
            Params p{.seq_len = 3, .n_q_heads = heads, .n_kv_heads = 1, .head_dim = dim,
                     .kv_type = type, .query = q, .key = data, .value = data, .block_table = table,
                     .block_size = 1, .num_blocks = 2, .softcap = 2, .backend = backend};
            if (flash_decode(p, out) != Status::Ok ||
                flash_decode_split_kv(p, 0, 1, split) != Status::Ok ||
                flash_decode_reduce_splits(heads, dim, {&split, 1}, out) != Status::Ok)
                return 1;
        }
    }
    return allocations != before;
}
