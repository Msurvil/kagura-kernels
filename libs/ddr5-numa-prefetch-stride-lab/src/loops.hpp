#pragma once

#include "ddr5/kernel.hpp"

#include <algorithm>

namespace ddr5::detail {

inline std::size_t line_count(Words data) noexcept {
    return data.size() / words_per_line + (data.size() % words_per_line != 0);
}

// A full streaming step consumes one cache line from each input.
template<class Ops, Hint H, bool Dot>
Checksum stream(Words data, Words right, std::size_t lead) noexcept {
    Ops ops;
    const auto lines = line_count(data);
    std::size_t i = 0;
    for (; i < data.size() / words_per_line; ++i) {
        if constexpr (H != Hint::NONE) {
            if (lead < lines - i) {
                const auto ahead = (i + lead) * words_per_line;
                prefetch(data.data() + ahead, H);
                if constexpr (Dot) prefetch(right.data() + ahead, H);
            }
        }
        const auto base = i * words_per_line;
        if constexpr (Dot) ops.dot(data.data() + base, right.data() + base);
        else ops.reduce(data.data() + base);
    }
    auto sum = ops.finish();
    for (auto word = i * words_per_line; word < data.size(); ++word) {
        if constexpr (Dot) sum += Checksum{data[word]} * right[word];
        else sum += data[word];
    }
    return sum;
}

// Distances count visits in traversal order. Restart lookahead at each column.
template<class Ops, Hint H, bool Indirect>
Checksum gather(Words data, Words indices, std::size_t stride, std::size_t lead) noexcept {
    Ops ops;
    const auto lines = line_count(data);
    const auto columns = Indirect ? 1 : std::min(lines, stride);
    for (std::size_t column = 0; column < columns; ++column) {
        const auto count = Indirect ? indices.size() : 1 + (lines - 1 - column) / stride;
        const auto offset = [&](std::size_t i) {
            if constexpr (Indirect) return std::size_t{indices[i]} * words_per_line;
            else return (column + i * stride) * words_per_line;
        };
        std::size_t i = 0;
        for (; count - i >= 8; i += 8) {
            if constexpr (H != Hint::NONE) {
                if (lead < count - i) {
                    const auto n = std::min<std::size_t>(8, count - i - lead);
                    for (std::size_t j = 0; j < n; ++j)
                        prefetch(data.data() + offset(i + lead + j), H);
                }
            }
            if constexpr (Indirect) ops.indirect(data.data(), indices.data() + i);
            else ops.strided(data.data() + offset(i), stride * words_per_line);
        }
        for (; i < count; ++i) {
            if constexpr (H != Hint::NONE) {
                if (lead < count - i) prefetch(data.data() + offset(i + lead), H);
            }
            ops.tail += data[offset(i)];
        }
    }
    return ops.finish();
}

template<class Ops, Hint H>
Checksum execute(Kernel::Operation op, Words data, Words extra, std::size_t stride, std::size_t lead) noexcept {
    if (op == Kernel::Operation::stream || op == Kernel::Operation::dot) {
        if (op == Kernel::Operation::stream) return stream<Ops, H, false>(data, {}, lead);
        return stream<Ops, H, true>(data, extra, lead);
    }
    if (op == Kernel::Operation::columns) return gather<Ops, H, false>(data, {}, stride, lead);
    return gather<Ops, H, true>(data, extra, stride, lead);
}

template<class Ops>
Checksum dispatch(Kernel::Operation op, Words data, Words extra, std::size_t stride, Prefetch choice) noexcept {
    const auto d = choice.distance_lines;
    switch (choice.hint) {
    case Hint::T0:  return execute<Ops, Hint::T0>(op, data, extra, stride, d);
    case Hint::T1:  return execute<Ops, Hint::T1>(op, data, extra, stride, d);
    case Hint::T2:  return execute<Ops, Hint::T2>(op, data, extra, stride, d);
    case Hint::NTA: return execute<Ops, Hint::NTA>(op, data, extra, stride, d);
    default:        return execute<Ops, Hint::NONE>(op, data, extra, stride, 0);
    }
}

#ifdef DDR5_HAS_AVX2
Checksum avx2(Kernel::Operation op, Words data, Words extra, std::size_t stride, Prefetch choice) noexcept;
#endif

} // namespace ddr5::detail
