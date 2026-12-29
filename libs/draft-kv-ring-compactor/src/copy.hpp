#pragma once

#include <cstddef>

namespace draft_kv::detail {

using copy_function = void (*)(std::byte*, const std::byte*, std::size_t) noexcept;

copy_function row_copier() noexcept;

#ifdef DRAFT_KV_HAS_AVX2
void copy_avx2(std::byte* destination, const std::byte* source, std::size_t bytes) noexcept;
#endif

} // namespace draft_kv::detail
