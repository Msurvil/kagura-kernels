#include "ragged/metadata.hpp"

#include <cstddef>
#include <limits>

namespace ragged {
namespace {

status measure(std::span<const index> lengths, std::span<index> offsets,
               index& total) noexcept {
    constexpr auto limit = (std::numeric_limits<index>::max)();
    if (lengths.size() > static_cast<std::size_t>(limit)) {
        return status::overflow;
    }
    if (offsets.size() <= lengths.size()) {
        return status::buffer_too_short;
    }
    total = 0;
    for (index n : lengths) {
        if (n < 0) {
            return status::invalid_length;
        }
        if (n > limit - total) {
            return status::overflow;
        }
        total += n;
    }
    return status::ok;
}

void write_offsets(std::span<const index> lengths, std::span<index> offsets) noexcept {
    offsets[0] = 0;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        offsets[b + 1] = offsets[b] + lengths[b];
    }
}

} // namespace

status build_offsets(std::span<const index> lengths, std::span<index> offsets) noexcept {
    index total;
    const auto result = measure(lengths, offsets, total);
    if (result == status::ok) {
        write_offsets(lengths, offsets);
    }
    return result;
}

status build_metadata(std::span<const index> lengths, std::span<index> offsets,
                      std::span<index> sequences, std::span<index> positions) noexcept {
    index total;
    if (const auto s = measure(lengths, offsets, total); s != status::ok) {
        return s;
    }
    const auto count = static_cast<std::size_t>(total);
    if (sequences.size() < count || positions.size() < count) {
        return status::buffer_too_short;
    }
    write_offsets(lengths, offsets);
    std::size_t token = 0;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        for (index p = 0; p < lengths[b]; ++p, ++token) {
            sequences[token] = static_cast<index>(b);
            positions[token] = p;
        }
    }
    return status::ok;
}

} // namespace ragged
