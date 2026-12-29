#pragma once

#include "l2prefetch/stream.hpp"

namespace l2prefetch::detail {

std::uint64_t stream_avx2(std::span<const std::byte> data, std::size_t stride,
                          Setting setting) noexcept;

} // namespace l2prefetch::detail
