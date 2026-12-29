#pragma once

#include "ddr5/prefetch.hpp"

#include <cstdint>
#include <span>

namespace ddr5 {

using Word = std::uint32_t;
using Checksum = std::uint64_t;
using Words = std::span<const Word>;
inline constexpr std::size_t line_bytes = 64;
inline constexpr std::size_t words_per_line = line_bytes / sizeof(Word);

enum class Backend { automatic, scalar };

bool avx2_available() noexcept;

// Views borrow their inputs. Keep all spans alive and immutable, including indices.
class Kernel {
public:
    enum class Operation { stream, dot, columns, indirect };

    static Kernel stream(Words data) noexcept;
    static Kernel dot(Words left, Words right);
    static Kernel columns(Words data, std::size_t row_lines);
    static Kernel indirect(Words data, Words line_indices);

    Checksum reference() const noexcept;
    Checksum run(Prefetch choice = {}, Backend backend = Backend::automatic) const noexcept;
    std::size_t lines_touched() const noexcept;

private:
    Kernel(Operation operation, Words data, Words extra, std::size_t stride) noexcept
        : operation_(operation), data_(data), extra_(extra), stride_(stride) {}

    Operation operation_;
    Words data_;
    Words extra_;
    std::size_t stride_;
};

} // namespace ddr5
